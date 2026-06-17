"""Run the RAGAS eval and exit non-zero if thresholds fail."""
import sys

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from rag.config import get_settings
from rag.graph import build_graph
from rag.llm import get_llm
from rag.vectorstore import get_embeddings, load_vectorstore
from rag.evaluate import load_testset, build_eval_dataset, run_ragas, assert_thresholds

THRESHOLDS = {"faithfulness": 0.7, "answer_relevancy": 0.7, "context_precision": 0.6}


def main() -> None:
    s = get_settings()
    emb = get_embeddings(s.embedding_model)
    vs = load_vectorstore(emb, s.chroma_dir, s.collection_name)
    app = build_graph(vs, get_llm(s), s)

    dataset = build_eval_dataset(app, load_testset("eval/testset.json"))

    judge = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=s.gemini_model, google_api_key=s.gemini_api_key, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model=s.gemini_embedding_model, google_api_key=s.gemini_api_key
        )
    )
    scores = run_ragas(dataset, judge, judge_emb)
    print("RAGAS scores:", scores)

    failures = assert_thresholds(scores, THRESHOLDS)
    if failures:
        print("EVAL FAILED:", *failures, sep="\n  ")
        sys.exit(1)
    print("EVAL PASSED")


if __name__ == "__main__":
    main()
