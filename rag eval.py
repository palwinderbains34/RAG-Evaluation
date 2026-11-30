
import os
import re
import asyncio
from getpass import getpass
from typing import List, Dict
from deepeval.evaluate import AsyncConfig
from dotenv import load_dotenv
from openai import OpenAI

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import LLMTestCase
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    HallucinationMetric,
)
from deepeval import evaluate



load_dotenv()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DATASET_ALIAS = os.getenv("DEEPEVAL_DATASET_ALIAS", "test-doc-chat")

KNOWLEDGE_BASE = [
    (
        "The GridMind T-1 Contingency Analysis (CA) agent assesses "
        "system reliability by reasoning about potential contingencies "
        "and their impacts. It calculates base-case power flow without "
        "contingencies, applies each identified contingency iteratively, "
        "identifies the top-5 most critical lines, and uses tools to "
        "calculate the maximum overload percentage for each scenario."
    ),
    (
        "A critical concern with LLM-based agents is hallucination: "
        "plausible but incorrect information. GridMind mitigates it "
        "using structured function calls to prevent numerical fabrication, "
        "rigorous data validation with Pydantic schemas, grounding "
        "quantitative claims in solver outputs, and comprehensive "
        "result verification before generating a response."
    ),
]


def get_client():
    return OpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
    )



class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        super().__init__(GROQ_MODEL)

    def load_model(self):
        return get_client()

    def generate(self, prompt: str, schema=None):
        kwargs = {}

        if schema is not None:
            prompt += (
                "\nReturn only a JSON object matching this JSON schema:\n"
                + str(schema.model_json_schema())
            )

            kwargs["response_format"] = {
                "type": "json_object"
            }

        response = self.load_model().chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            reasoning_effort="low",
            **kwargs,
        )

        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            raise RuntimeError(
                "Groq returned an empty judge response."
            )

        if schema is not None:
            return schema.model_validate_json(answer)

        return answer

    async def a_generate(self, prompt: str, schema=None):
        return await asyncio.to_thread(
            self.generate, prompt, schema
        )

    def get_model_name(self):
        return GROQ_MODEL


def retrieve_context(question: str, k: int = 5) -> List[str]:
    stop_words = {"the", "a", "an", "is", "to", "of", "and", "in",
                  "what", "with", "does", "this", "based", "on"}
    words = set(re.findall(r"\w+", question.lower())) - stop_words

    def score(text):
        return len(words & set(re.findall(r"\w+", text.lower())))

    ranked = sorted(KNOWLEDGE_BASE, key=score, reverse=True)
    return [text for text in ranked if score(text) > 0][:k]


def query_rag(question: str, k: int = 5) -> Dict[str, object]:

    context = retrieve_context(question, k=k)

    response = get_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied reference text. "
                    "If the answer is missing, say you do not know. "
                    "Do not invent citations."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Reference text:\n" + "\n\n".join(context)
                    + "\n\nQuestion: " + question
                ),
            },
        ],
        reasoning_effort="low",
    )

    answer = response.choices[0].message.content

    if not answer or not answer.strip():
        raise RuntimeError(
            "Groq returned an empty answer."
        )

    return {"answer": answer, "context": context}


def ensure_dataset_with_goldens(alias: str) -> EvaluationDataset:
    """Create the local dataset with the original requested goldens."""

    requested_goldens = [
        Golden(
            input=(
                "Based on the text, what is the process "
                "the T-1 Contingency Analysis (CA) agent "
                "follows to assess system reliability?"
            ),
            expected_output=(
                "The T-1 Contingency Analysis (CA) agent "
                "relies on the LLM's ability to reason "
                "about potential contingencies and their "
                "impacts on system reliability[cite: 51]. "
                "[cite_start]First, the agent calculates "
                "the power flow for the base case without "
                "any contingencies[cite: 52]. "
                "[cite_start]After that, it iteratively "
                "applies each identified contingency to "
                "assess its impact on the system[cite: 52]. "
                "[cite_start]The objective of this process "
                "is for the agent to identify the top-5 "
                "most critical lines and then apply tools "
                "to calculate the maximum overload "
                "percentage for each scenario[cite: 53]."
            ),
            context=[KNOWLEDGE_BASE[0]],
        ),
        Golden(
            input=(
                "According to the document, what is the "
                "critical concern with LLM-based agents, "
                "and what four methods does GridMind use "
                "to mitigate this issue?"
            ),
            expected_output=(
                "A critical concern with LLM-based agents "
                "is hallucination, which is the generation "
                "of plausible but incorrect information"
                "[cite: 61]. "
                "[cite_start]GridMind mitigates this issue "
                "through four specific methods:\n\n"
                "* (1) It uses structured function calls "
                "that prevent numerical fabrication "
                "[cite: 62][cite_start].\n"
                "* (2) It performs rigorous data validation "
                "using Pydantic schemas "
                "[cite: 62][cite_start].\n"
                "* (3) It grounds all quantitative claims "
                "in solver outputs "
                "[cite: 62][cite_start].\n"
                "* (4) It conducts comprehensive result "
                "verification before generating a response "
                "[cite: 62]."
            ),
            context=[KNOWLEDGE_BASE[1]],
        ),
    ]

    
    dataset = EvaluationDataset(goldens=requested_goldens)
    return dataset


def main():

    if os.getenv("ENV", "local").lower() != "production":
        load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
           "Set GROQ_API_KEY in your .env file."
    )

  
    print(f"Ingestion complete. {len(KNOWLEDGE_BASE)} passages ready.")

  
    dataset = ensure_dataset_with_goldens(DATASET_ALIAS)
    print(
        f"Dataset '{DATASET_ALIAS}' is ready "
        f"with {len(dataset.goldens)} goldens."
    )
 
   
    for golden in dataset.goldens:
        try:
            result = query_rag(golden.input)
            context = result["context"]
            if isinstance(context, str):
                context = [context]

            test_case = LLMTestCase(
                input=golden.input,
                actual_output=result["answer"],
                expected_output=golden.expected_output,
                retrieval_context=context,
                context=golden.context,
            )
            dataset.add_test_case(test_case)

        except Exception as e:
            print(f"Failed to build test case for: {golden.input}\nError: {e}")
            raise

    judge = GroqJudge()
    metrics = [
        AnswerRelevancyMetric(model=judge),
        FaithfulnessMetric(model=judge),
        ContextualPrecisionMetric(model=judge),
        ContextualRecallMetric(model=judge),
        ContextualRelevancyMetric(model=judge),
        HallucinationMetric(model=judge),
    ]

    evaluate(
    test_cases=dataset.test_cases,
    metrics=metrics,
    async_config=AsyncConfig(run_async=False),
)


if __name__ == "__main__":
    main()
