import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional

from ogb.graphproppred import PygGraphPropPredDataset
from openai import OpenAI
from torch_geometric.data import Data

"""
LLM-based evaluation for OGBG-Code2 function name prediction.

PyG AST graphs -> text prompts -> GPT-4
zero-shot baseline

Set API key first
export OPENAI_API_KEY="your-openai-key"

Usage:
 --num-samples    Number of test samples to evaluate; useful for debugging  (default: 24,027)
 --model          OpenAI model name (default: gpt-4)
 --temperature    Sampling temperature (default: 0.7)
 --max-tokens     Maximum tokens in response (default: 256)
 --output-file    Output JSON file for results (default: llm_eval_results.json)
 --seed           Random seed for sampling (default: 42)
"""


def graph2prompt(graph: Data, allowed_tokens: Optional[List[str]] = None) -> str:
    """
    Convert a PyG graph (AST) to a text prompt for LLM evaluation.

    Args:
        graph: PyTorch Geometric Data object representing the AST.
        allowed_tokens: Optional list of allowed tokens for prediction.

    Returns:
        A string prompt describing the graph for LLM input.
    """
    num_nodes = int(graph.num_nodes)
    edge_index = graph.edge_index

    node_list = ", ".join([f"node {i}" for i in range(num_nodes)])

    edge_tuples = []
    if edge_index is not None and edge_index.size(1) > 0:
        for i in range(edge_index.size(1)):
            edge_tuples.append(f"({int(edge_index[0, i])}, {int(edge_index[1, i])})")
    edge_list = ", ".join(edge_tuples)

    token_str = ""
    if allowed_tokens:
        token_str = f"\n\ntokens = {{{', '.join(allowed_tokens)}}}"

    return f"""The following is a graphical representation of an AST. This AST contains a python function, and is in the format G = (V, E). Given this AST, predict the name of the function.

G = (V, E), where V = {{{node_list}}} and E = {{{edge_list}}}

Predict the function name. Note that you may only use the following as your list of tokens{token_str}"""


def prompt2gpt(prompt: str, model: str = "gpt-4", **kwargs) -> str:
    """
    Send a prompt to OpenAI's GPT model and return the response.

    Args:
        prompt: The input prompt string.
        model: OpenAI model name (default: gpt-4).
        **kwargs: Additional arguments (api_key, temperature, max_tokens).

    Returns:
        The model's response text.
    """
    api_key = kwargs.get("api_key", os.environ.get("OPENAI_API_KEY"))
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=kwargs.get("temperature", 0.7),
        max_tokens=kwargs.get("max_tokens", 256),
    )

    return response.choices[0].message.content.strip()


def compute_f1(pred_tokens: List[str], gt_tokens: List[str]) -> float:
    """
    Compute F1 score between predicted and ground truth token sequences.
    """
    pred_set = set(pred_tokens)
    gt_set = set(gt_tokens)

    if len(pred_set) == 0 and len(gt_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(gt_set) == 0:
        return 0.0

    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set)
    recall = tp / len(gt_set)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def evaluate(
    graphs: List[Data],
    ground_truth_labels: List[str],
    allowed_tokens: Optional[List[str]] = None,
    model: str = "gpt-4",
    verbose: bool = True,
    **kwargs,
) -> Dict[str, Any]:
    """
    Evaluate GPT predictions against ground truth labels.

    Args:
        graphs: List of PyG Data objects (AST graphs).
        ground_truth_labels: List of ground truth function names.
        allowed_tokens: Optional list of allowed tokens for prediction.
        model: OpenAI model to use.
        verbose: Whether to print progress.
        **kwargs: Additional arguments passed to API calls.

    Returns:
        Dictionary containing per-sample results and aggregate metrics.
    """
    results = []
    correct = 0
    f1_scores = []

    for idx, (graph, ground_truth) in enumerate(zip(graphs, ground_truth_labels)):
        if verbose:
            print(f"Processing {idx + 1}/{len(graphs)}")

        prompt = graph2prompt(graph, allowed_tokens=allowed_tokens)
        prediction = prompt2gpt(prompt, model=model, **kwargs)

        # Tokenize for F1 computation (split on spaces/underscores)
        pred_tokens = prediction.strip().lower().replace("_", " ").split()
        gt_tokens = ground_truth.strip().lower().replace("_", " ").split()

        f1 = compute_f1(pred_tokens, gt_tokens)
        f1_scores.append(f1)

        match = prediction.strip().lower() == ground_truth.strip().lower()
        if match:
            correct += 1

        results.append(
            {
                "index": idx,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "match": match,
                "f1": f1,
            }
        )

    total = len(graphs)
    avg_f1 = sum(f1_scores) / total if total > 0 else 0.0

    return {
        "results": results,
        "f1_score": avg_f1 * 100,
        "accuracy": (correct / total) * 100,
        "exact_matches": correct,
        "total": total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--num-samples",
        type=int,
        default=24027,
        help="Number of samples to evaluate (default: 24027)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4",
        help="OpenAI model to use (default: gpt-4)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens in response (default: 256)",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="llm_eval_results.json",
        help="Output file for results (default: llm_eval_results.json)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )

    args = parser.parse_args()

    # Load OGBG-Code2 dataset
    print("Loading OGBG-Code2 dataset...")
    dataset = PygGraphPropPredDataset(name="ogbg-code2", root="dataset/")
    split_idx = dataset.get_idx_split()
    test_idx = split_idx["test"]

    # Sample from test set
    random.seed(args.seed)
    sample_indices = random.sample(list(test_idx.numpy()), min(args.num_samples, len(test_idx)))

    graphs = [dataset[i] for i in sample_indices]
    labels = [" ".join(dataset[i].y) for i in sample_indices]  # Join sub-tokens

    print(f"Evaluating {len(graphs)} samples...")
    print(f"Model: {args.model}")

    # Run evaluation
    results = evaluate(
        graphs=graphs,
        ground_truth_labels=labels,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    # Print summary
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(f"Total samples: {results['total']}")
    print(f"F1 Score: {results['f1_score']:.2f}%")
    print(f"Exact Match Accuracy: {results['accuracy']:.2f}%")
    print(f"Exact Matches: {results['exact_matches']}/{results['total']}")

    # Save results
    with open(args.output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
