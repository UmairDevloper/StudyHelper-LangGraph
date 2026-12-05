"""
Study Helper - terminal version.

Flow:
  1. You enter a topic.
  2. The model writes a study syllabus.
  3. You choose whether to take a quiz.
  4. The model writes 10 questions; you type your answers.
  5. The answers are graded with feedback.
  6. If the score is below the pass mark, a short revision guide is written
     and a new quiz is generated (up to MAX_ATTEMPTS attempts).

Setup:
  pip install langgraph langchain-groq python-dotenv pydantic
  Create a .env file next to this script containing:
      GROQ_API_KEY=your_key_here
  Run:
      python study_helper.py
"""

import os
import sys
import uuid
from functools import lru_cache
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
PASS_MARK = 7  # score needed (out of NUM_QUESTIONS) to skip revision
MAX_ATTEMPTS = 3  # maximum number of quiz attempts
NUM_QUESTIONS = 10

# Model used for the syllabus, quiz and revision guide.
MODEL_NAME = os.getenv("STUDY_MODEL", "openai/gpt-oss-20b")
# Model used for grading. A larger model grades more fairly, for example:
#   GRADER_MODEL=openai/gpt-oss-120b
GRADER_MODEL_NAME = os.getenv("GRADER_MODEL", MODEL_NAME)


# gpt-oss models "think" before answering, and the thinking uses up the same token
# budget as the answer. If the budget runs out first, the reply is empty
# (finish_reason: length). A low reasoning effort and a larger budget prevent that.
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "8000"))
REASONING_EFFORT = os.getenv(
    "REASONING_EFFORT", "low"
)  # low, medium, high or "default"


@lru_cache(maxsize=None)
def get_model(name: str) -> ChatGroq:
    options = {"model": name, "temperature": 0, "max_tokens": MAX_TOKENS}
    if "gpt-oss" in name.lower() and REASONING_EFFORT.lower() != "default":
        options["reasoning_effort"] = REASONING_EFFORT.lower()
    return ChatGroq(**options)


# ----------------------------------------------------------------------------
# Schemas and state
# ----------------------------------------------------------------------------
class QA(BaseModel):
    question: str = Field(description="The quiz question")
    answer: str = Field(description="A short, correct answer (one or two sentences)")


class QuestionAnswerQuiz(BaseModel):
    items: list[QA] = Field(
        description="A list of quiz questions and their correct answers"
    )


class QuestionGrade(BaseModel):
    number: int = Field(description="Question number, starting at 1")
    correct: bool = Field(
        description="True if the student's answer is correct in meaning"
    )
    reason: str = Field(description="One short sentence explaining the verdict")


class GradingResult(BaseModel):
    grades: list[QuestionGrade] = Field(description="One grade per question")


class StudyHelperState(TypedDict, total=False):
    topic: str
    context: str
    take_quiz: Literal["yes", "no"]
    quiz: list[dict]  # [{"question": ..., "answer": ...}]
    user_answers: list[str]
    quiz_score: int
    attempts: int
    feedback: list[dict]  # per-question results of the latest attempt


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def structured_invoke(llm, schema, prompt: str, tries: int = 3):
    """Call the model with structured output, retrying if it fails."""
    structured = llm.with_structured_output(schema, method="json_schema")
    last_error = None
    for _ in range(tries):
        try:
            return structured.invoke(prompt)
        except Exception as error:  # the model sometimes returns invalid output
            last_error = error
    raise RuntimeError(
        f"The model failed to return a valid {schema.__name__} after {tries} tries: {last_error}"
    )


def invoke_text(llm, prompt: str, tries: int = 3) -> str:
    """Call the model for plain text, retrying if the reply is empty.

    Reasoning models such as gpt-oss can occasionally return an empty message
    (for example when the reply is cut off), so an empty reply is treated as a failure.
    """
    finish_reason = "unknown"
    for _ in range(tries):
        response = llm.invoke(prompt)
        text = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        if text.strip():
            return text
        finish_reason = str(
            getattr(response, "response_metadata", {}).get("finish_reason", "unknown")
        )
    raise RuntimeError(
        f"The model returned an empty reply {tries} times (finish_reason: {finish_reason}). "
        "If it says 'length', the model ran out of tokens while thinking: raise MAX_TOKENS "
        f"(currently {MAX_TOKENS}), set REASONING_EFFORT=low, or try a more specific topic."
    )


# ----------------------------------------------------------------------------
# Graph nodes
# ----------------------------------------------------------------------------
def generate_syllabus(state: StudyHelperState):
    prompt = (
        f"Generate a detailed syllabus for studying the topic: {state['topic']}. "
        "Include key concepts, subtopics, and suggested resources. "
        "If the topic is unfamiliar or ambiguous, state in one sentence what you assume "
        "it means and continue; do not ask questions."
    )
    
    return {"context": invoke_text(get_model(MODEL_NAME), prompt)}


def quiz_decision(state: StudyHelperState):
    decision = interrupt("Do you want to take a quiz after studying? (yes/no)")
    return {
        "take_quiz": "yes" if str(decision).strip().lower() in {"yes", "y"} else "no"
    }


def route_quiz_decision(state: StudyHelperState) -> str:
    return state["take_quiz"]


def generate_quiz(state: StudyHelperState):
    prompt = (
        f"Based only on the following study material, generate a quiz with exactly "
        f"{NUM_QUESTIONS} questions. Each question needs a short, correct answer. "
        "Only ask questions that can be answered from the material, and do not assume "
        f"features that may not exist.\n\n{state['context']}"
    )
    if not state.get("context", "").strip():
        raise RuntimeError("There is no study material to build a quiz from.")

    quiz = []
    for _ in range(3):  # the model sometimes returns an empty list; try again
        result = structured_invoke(get_model(MODEL_NAME), QuestionAnswerQuiz, prompt)
        quiz = [qa.model_dump() for qa in result.items][:NUM_QUESTIONS]
        if quiz:
            break
    if not quiz:
        raise RuntimeError(
            "The model returned an empty quiz 3 times. Please try again."
        )
    return {"quiz": quiz}


def evaluate_quiz(state: StudyHelperState):
    quiz = state["quiz"]
    questions = [q["question"] for q in quiz]

    # Human in the loop: the terminal collects the answers and resumes the graph.
    user_answers = interrupt({
        "questions": questions,
        "instructions": "Answer each question in the same order.",
    })

    items = "\n\n".join(
        f"{i}. Question: {q['question']}\n"
        f"   Reference answer: {q['answer']}\n"
        f"   Student answer: {answer}"
        for i, (q, answer) in enumerate(zip(quiz, user_answers), start=1)
    )
    prompt = (
        "You are a fair grader. For each numbered item, decide whether the student's "
        "answer is correct in meaning. Accept different wording, shorter answers and "
        "extra detail as long as the key idea matches the reference answer. "
        f"Return exactly {len(quiz)} grades, numbered 1 to {len(quiz)}.\n\n{items}"
    )
    grading = structured_invoke(get_model(GRADER_MODEL_NAME), GradingResult, prompt)

    by_number = {g.number: g for g in grading.grades}
    feedback = []
    for i, (q, answer) in enumerate(zip(quiz, user_answers), start=1):
        grade = by_number.get(i)
        feedback.append({
            "question": q["question"],
            "reference": q["answer"],
            "user_answer": answer,
            "correct": bool(grade.correct) if grade else False,
            "reason": grade.reason
            if grade
            else "The grader returned no verdict for this question.",
        })

    return {
        "user_answers": user_answers,
        "quiz_score": sum(item["correct"] for item in feedback),
        "attempts": state.get("attempts", 0) + 1,
        "feedback": feedback,
    }


def check_score_for_revision(state: StudyHelperState) -> str:
    if state["quiz_score"] < PASS_MARK and state.get("attempts", 0) < MAX_ATTEMPTS:
        return "revise"
    return "done"


def generate_revision(state: StudyHelperState):
    missed = [
        item["question"] for item in state.get("feedback", []) if not item["correct"]
    ]
    missed_text = "\n- ".join(missed) if missed else "(none recorded)"
    prompt = (
        f"A learner is studying: {state['topic']}. They answered these quiz questions "
        f"incorrectly:\n- {missed_text}\n\n"
        "Write a short revision guide that explains the concepts behind these questions, "
        f"using this study material as the basis:\n\n{state['context']}"
    )
    return {"context": invoke_text(get_model(MODEL_NAME), prompt)}


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def build_workflow():
    graph = StateGraph(StudyHelperState)

    graph.add_node("generate_content", generate_syllabus)
    graph.add_node("quiz_decision", quiz_decision)
    graph.add_node("generate_quiz", generate_quiz)
    graph.add_node("evaluate_quiz", evaluate_quiz)
    graph.add_node("generate_revision", generate_revision)

    graph.add_edge(START, "generate_content")
    graph.add_edge("generate_content", "quiz_decision")
    graph.add_conditional_edges(
        "quiz_decision", route_quiz_decision, {"yes": "generate_quiz", "no": END}
    )
    graph.add_edge("generate_quiz", "evaluate_quiz")
    graph.add_conditional_edges(
        "evaluate_quiz",
        check_score_for_revision,
        {"revise": "generate_revision", "done": END},
    )
    graph.add_edge("generate_revision", "generate_quiz")

    # interrupt() needs a checkpointer so the graph can pause and resume.
    return graph.compile(checkpointer=InMemorySaver())


# ----------------------------------------------------------------------------
# Terminal interface
# ----------------------------------------------------------------------------
def ask_user(value):
    """Turn a graph interrupt into a terminal prompt and return the user's reply."""
    if isinstance(value, dict) and "questions" in value:
        print("\n" + "=" * 60)
        print("QUIZ - answer each question (press Enter to skip one)")
        print("=" * 60)
        answers = []
        for i, question in enumerate(value["questions"], start=1):
            print(f"\nQ{i}. {question}")
            answers.append(input("Your answer: ").strip())
        return answers

    prompt = str(value)
    while True:
        reply = input(f"\n{prompt} ").strip().lower()
        if "(yes/no)" not in prompt or reply in {"yes", "y", "no", "n"}:
            return reply
        print("Please type yes or no.")

# Nodes whose text is streamed to the terminal, and the heading shown above each one.
SECTION_TITLES = {
    "generate_content": "STUDY MATERIAL",
    "generate_revision": "REVISION GUIDE",
}


def print_section_header(node: str):
    print("\n" + "=" * 60)
    print(SECTION_TITLES[node])
    print("=" * 60)


def show_results(update: dict):
    """Print the grading results. `update` is what the evaluate_quiz node returned."""
    feedback = update.get("feedback", [])
    print("\n" + "=" * 60)
    print(
        f"RESULTS (attempt {update['attempts']}): {update['quiz_score']}/{len(feedback)}"
    )
    print("=" * 60)
    for i, item in enumerate(feedback, start=1):
        mark = "[OK]" if item["correct"] else "[X] "
        print(f"\n{i}. {mark} {item['question']}")
        if not item["correct"]:
            print(f"   Your answer: {item['user_answer'] or '(blank)'}")
            print(f"   Expected:    {item['reference']}")
        print(f"   {item['reason']}")
    if update["quiz_score"] < PASS_MARK and update["attempts"] < MAX_ATTEMPTS:
        print(
            f"\nBelow the pass mark of {PASS_MARK} - writing a revision guide, then a new quiz."
        )


def stream_graph(workflow, payload, config):
    """Run the graph until it finishes or pauses, printing text as it is generated.

    Returns the value of the pending interrupt, or None when the graph has finished.
    """
    pending = None
    open_node = None  # node whose text is streaming right now
    streamed = set()  # nodes that streamed at least one token

    for mode, data in workflow.stream(
        payload, config, stream_mode=["messages", "updates"]
    ):
        if mode == "messages":
            # data = (message_chunk, metadata); metadata says which node is calling the model
            chunk, metadata = data
            node = metadata.get("langgraph_node")
            text = chunk.content
            if node in SECTION_TITLES and isinstance(text, str) and text:
                if open_node != node:
                    print_section_header(node)
                    open_node = node
                    streamed.add(node)
                print(text, end="", flush=True)
            continue

        # mode == "updates": a node finished, or the graph paused for input
        if open_node:
            print()  # end the streamed line
            open_node = None

        if "__interrupt__" in data:
            pending = data["__interrupt__"][0].value
            continue

        for node, update in data.items():
            update = update or {}
            if node in SECTION_TITLES:
                # Fallback: if the model did not stream, print the finished text instead.
                if node not in streamed and update.get("context"):
                    print_section_header(node)
                    print(update["context"])
                streamed.discard(node)
            elif node == "evaluate_quiz":
                show_results(update)

    return pending


def run_cli():
    if not os.getenv("GROQ_API_KEY"):
        sys.exit(
            "GROQ_API_KEY not found. Create a .env file containing: GROQ_API_KEY=your_key_here"
        )

    workflow = build_workflow()

    topic = input("What topic do you want to study? ").strip()
    if not topic:
        sys.exit("No topic entered.")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # new thread every run
    payload = {"topic": topic}

    print("\nGenerating your study material...")
    while True:
        pending = stream_graph(workflow, payload, config)
        if pending is None:
            break

        reply = ask_user(pending)
        if isinstance(reply, list):
            print("\nGrading your answers...")
        elif reply in {"yes", "y"}:
            print("\nPreparing your quiz...")
        payload = Command(resume=reply)

    final = workflow.get_state(config).values
    print("\n" + "=" * 60)
    if "quiz_score" in final:
        total = len(final.get("quiz", []))
        status = "Passed" if final["quiz_score"] >= PASS_MARK else "Not passed yet"
        print(
            f"Finished. Final score: {final['quiz_score']}/{total} "
            f"after {final['attempts']} attempt(s). {status}."
        )
    else:
        print("Finished. Happy studying!")


if __name__ == "__main__":
    # Avoid UnicodeEncodeError on Windows terminals when the model prints special characters.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        run_cli()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")