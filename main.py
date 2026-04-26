import asyncio
import logging
import json

import dspy
from litellm import supports_reasoning
import mlflow
from dspy.datasets.gsm8k import GSM8K, gsm8k_metric


logger = logging.getLogger()


def add(x: float, y: float) -> float:
    """add two numbers"""
    return x + y


def multiply(x: float, y: float) -> float:
    """multiply two numbers"""
    return x * y


def pow(x: float, exponent: float) -> float:
    """exponentiate a number by another number"""
    return x**exponent


class AnswerQuestion(dspy.Signature):
    question: str = dspy.InputField()
    # reasoning: dspy.Reasoning = dspy.OutputField()
    answer: str = dspy.OutputField()


async def main():
    gsm8k = GSM8K()
    test_examples = gsm8k.test[:2]
    model_name = "together_ai/ServiceNow-AI/Apriel-1.6-15b-Thinker"
    logger.info(f"supports_reasoning: {supports_reasoning(model_name)}")
    lm_for_react_agent = dspy.LM(
        model=model_name,
        max_tokens=10_000,
    )
    react_agent = dspy.ReAct(signature=AnswerQuestion, tools=[add, multiply, pow])
    with dspy.context(lm=lm_for_react_agent):
        prediction_coros = [
            react_agent.aforward(question=example.question) for example in test_examples
        ]
        predictions = await asyncio.gather(*prediction_coros)
    for example, pred in zip(test_examples, predictions):
        log_results(example, pred)


def log_results(example: dspy.Example, pred: dspy.Prediction) -> None:
    logger.info(f"question: {example.question}")
    logger.info(f"gold answer: {example.answer}")
    logger.info(f"prediction reasoning: {pred.reasoning}")
    logger.info(f"prediction answer: {pred.answer}")
    logger.info(f"correct: {gsm8k_metric(example, pred)}")
    logger.info(json.dumps(pred.toDict(), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    logging.basicConfig(level="DEBUG")
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("agent-rl")
    mlflow.dspy.autolog(
        log_compiles=True,  # Logs a new run for every optimizer .compile() call
        log_evals=True,  # Logs results of dspy.Evaluate calls
        log_traces_from_compile=True,  # Captures detailed LLM traces during optimization
        log_traces_from_eval=True,  # Captures detailed LLM traces during evaluation
    )
    asyncio.run(main())
