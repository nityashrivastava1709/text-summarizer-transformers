# ============================================================
#   AI Text Summarizer — Python 3.14 Compatible
#   Uses: HuggingFace Transformers + Pipeline + ROUGE Scores
#
#   INSTALL DEPENDENCIES FIRST (run in terminal):
#   pip install "transformers>=5.0.0" rouge-score sentencepiece onnxruntime
# ============================================================

# ── Standard library imports (built into Python, no install needed) ──
import sys
import textwrap

# ── Version check: warn if Python is too old ──────────────────────────
if sys.version_info < (3, 10):
    print("Warning: This script is designed for Python 3.10+. Please upgrade.")
    sys.exit(1)

# ── Third-party imports ───────────────────────────────────────────────
try:
    from transformers import pipeline
    from rouge_score import rouge_scorer
except ImportError as e:
    print(f"\nMissing library: {e}")
    print("Please run: pip install transformers rouge-score sentencepiece onnxruntime")
    sys.exit(1)


# ============================================================
# CONFIGURATION — tweak these values to experiment
# ============================================================

MODEL_NAME = "facebook/bart-large-cnn"   # Best for news/article summarization
MAX_LENGTH = 130    # Max tokens in the generated summary
MIN_LENGTH = 30     # Min tokens in the generated summary
LINE_WIDTH = 70     # Width for text wrapping in output


# ============================================================
# SAMPLE TEXTS — built-in examples to test the summarizer
# ============================================================

SAMPLE_TEXTS: dict[str, dict[str, str]] = {
    "1": {
        "title": "Artificial Intelligence",
        "text": (
            "Artificial intelligence (AI) is rapidly transforming industries around the world. "
            "From healthcare to finance, AI-powered tools are helping professionals make faster "
            "and more accurate decisions. Machine learning algorithms can now detect diseases from "
            "medical images, predict stock market trends, and even write computer code. However, "
            "experts warn that AI also brings challenges such as job displacement, privacy concerns, "
            "and the risk of biased decision-making. Governments and companies are now working "
            "together to create regulations that ensure AI is developed responsibly and ethically "
            "for the benefit of all humanity."
        ),
        "reference": (
            "AI is transforming industries but brings challenges like job loss and bias. "
            "Governments are working on ethical regulations."
        ),
    },
    "2": {
        "title": "Climate Change",
        "text": (
            "Climate change is one of the most pressing issues facing our planet today. "
            "Scientists have documented a steady rise in global temperatures over the past century, "
            "largely due to human activities such as burning fossil fuels and deforestation. "
            "The consequences include more frequent and severe weather events, rising sea levels, "
            "and the loss of biodiversity. Many countries have pledged to reduce carbon emissions "
            "and transition to renewable energy sources like solar and wind power. However, progress "
            "has been slow, and many activists argue that governments and corporations must act "
            "more urgently to prevent catastrophic environmental damage in the coming decades."
        ),
        "reference": (
            "Climate change caused by human activity leads to extreme weather and rising seas. "
            "Countries are slowly transitioning to renewable energy."
        ),
    },
    "3": {
        "title": "Space Exploration",
        "text": (
            "Space exploration has entered a new era with private companies like SpaceX and "
            "Blue Origin joining government agencies like NASA in the race to explore the cosmos. "
            "Recent achievements include the successful landing of rovers on Mars, the launch of "
            "the James Webb Space Telescope which can see farther into the universe than ever before, "
            "and plans for a return to the Moon by the end of this decade. Scientists hope that "
            "exploring other planets will not only answer fundamental questions about the origin of "
            "life but also open possibilities for human settlement beyond Earth in the future."
        ),
        "reference": (
            "Private companies and NASA are advancing space exploration with Mars rovers, "
            "new telescopes, and Moon missions to explore the possibility of life."
        ),
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def divider(char: str = "─", width: int = LINE_WIDTH) -> None:
    """Prints a visual divider line."""
    print(char * width)


def wrapped_print(text: str, indent: int = 0) -> None:
    """Prints text with word-wrapping and optional indent."""
    prefix = " " * indent
    for line in textwrap.wrap(text.strip(), width=LINE_WIDTH - indent):
        print(prefix + line)


from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def load_model():
    print("\nLoading model...\n")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    
    return tokenizer, model

def summarize(model_data, text: str) -> str:
    tokenizer, model = model_data
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=MAX_LENGTH,
        min_length=MIN_LENGTH,
        num_beams=4
    )
    
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def evaluate_rouge(generated: str, reference: str) -> dict:
    """
    Calculates ROUGE scores — measures how good the summary is.

    What each score means:
      ROUGE-1  →  how many individual words match
      ROUGE-2  →  how many two-word phrases match
      ROUGE-L  →  longest sequence of words that appear in order

    Score range: 0.0 (nothing matches) to 1.0 (perfect match)
    Typical good scores for news summarization: 0.3 to 0.5

    Args:
        generated  : summary produced by the model
        reference  : human-written "ideal" summary to compare against

    Returns:
        dict with rouge1, rouge2, rougeL score objects
    """
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,   # treats "running" and "run" as the same word
    )
    return scorer.score(reference, generated)


def print_rouge(scores: dict) -> None:
    """Pretty-prints ROUGE evaluation scores."""
    print("\n  ROUGE Scores  (0.0 = no match   |   1.0 = perfect match)")
    divider("·", LINE_WIDTH)
    print(f"  ROUGE-1  word overlap      →  {scores['rouge1'].fmeasure:.3f}")
    print(f"  ROUGE-2  phrase overlap    →  {scores['rouge2'].fmeasure:.3f}")
    print(f"  ROUGE-L  sequence overlap  →  {scores['rougeL'].fmeasure:.3f}")


# ============================================================
# MENU HANDLERS
# ============================================================

def handle_sample(summarizer: pipeline) -> None:
    """Lets the user pick a built-in sample text and summarizes it."""
    print("\nAvailable sample texts:")
    for key, val in SAMPLE_TEXTS.items():
        print(f"  [{key}]  {val['title']}")

    choice = input("\nChoose a sample (1 / 2 / 3): ").strip()

    if choice not in SAMPLE_TEXTS:
        print("  Invalid choice. Returning to menu.\n")
        return

    item = SAMPLE_TEXTS[choice]

    print("\nOriginal Text:")
    divider()
    wrapped_print(item["text"])

    print("\nGenerating summary...")
    summary = summarize(summarizer, item["text"])

    print("\nGenerated Summary:")
    divider()
    wrapped_print(summary)

    # Evaluate against the pre-written reference summary
    scores = evaluate_rouge(summary, item["reference"])
    print_rouge(scores)

    print("\n  Reference Summary (human-written ideal):")
    wrapped_print(item["reference"], indent=2)
    print()


def handle_custom(summarizer: pipeline) -> None:
    """Accepts user-typed text and summarizes it."""
    print("\nPaste or type your text below.")
    print("Press ENTER on a blank line when finished.\n")

    lines: list[str] = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)

    user_text = " ".join(lines).strip()

    if len(user_text.split()) < 30:
        print("\n  Text too short — please enter at least 30 words.\n")
        return

    print("\nGenerating summary...")
    summary = summarize(summarizer, user_text)

    print("\nGenerated Summary:")
    divider()
    wrapped_print(summary)
    print()

    # Optional ROUGE evaluation
    want_eval = input(
        "Evaluate with ROUGE? You'll need to type a reference summary (yes / no): "
    ).strip().lower()

    if want_eval == "yes":
        print("Type your reference/ideal summary and press ENTER:")
        reference = input("> ").strip()
        if reference:
            scores = evaluate_rouge(summary, reference)
            print_rouge(scores)
        else:
            print("  No reference entered. Skipping ROUGE.")
    print()


# ============================================================
# MAIN PROGRAM
# ============================================================

def main() -> None:
    divider("=")
    print("        AI TEXT SUMMARIZER  |  Python 3.10+ / 3.14 Ready")
    print(f"        Model : {MODEL_NAME}")
    divider("=")

    # Load model once — reused for all summaries in this session
    summarizer = load_model()

    # Menu loop
    while True:
        print("MENU")
        divider()
        print("  [1]  Summarize a sample text (built-in examples)")
        print("  [2]  Summarize your own text")
        print("  [3]  Exit")
        divider()

        choice = input("Enter choice (1 / 2 / 3): ").strip()

        # match/case is Python 3.10+ syntax — clean alternative to if/elif chains
        match choice:
            case "1":
                handle_sample(summarizer)
            case "2":
                handle_custom(summarizer)
            case "3":
                print("\nGoodbye!\n")
                break
            case _:
                print("  Please enter 1, 2, or 3.\n")


if __name__ == "__main__":
    main()
