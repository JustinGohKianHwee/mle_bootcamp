"""Day 15 multimodal + I2I cold-start experiment.

This module creates a controlled synthetic setup where:

    hidden item semantics
        -> generate text/image/metadata vectors
        -> also influence user-item labels

So the experiment asks:

    Can semantic item features and I2I scores help when item IDs are weak,
    especially for cold-start items?

It does NOT claim the vectors understand real images.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from bootcamp.features.i2i_graph import I2IGraph, batch_i2i_scores, build_i2i_graph
from bootcamp.features.multimodal_items import (
    MultimodalItemFeatureBatch,
    generate_synthetic_multimodal_item_features,
    l2_normalize,
)
from bootcamp.metrics.auc import binary_auc
from bootcamp.models.day15_semantic_ranker import Day15SemanticRanker


@dataclass(frozen=True)
class Day15Example:
    user_id: int
    item_id: int
    category_id: int
    brand_id: int
    price_bucket_id: int
    label: int
    item_age: str


@dataclass(frozen=True)
class Day15Catalog:
    num_users: int
    num_items: int
    num_categories: int
    num_brands: int
    num_price_buckets: int
    modality_dim: int
    cold_item_ids: frozenset[int]
    category_by_item: Tensor
    brand_by_item: Tensor
    price_by_item: Tensor
    features: MultimodalItemFeatureBatch
    text_by_item: Tensor
    image_by_item: Tensor
    metadata_by_item: Tensor
    fused_by_item: Tensor


@dataclass(frozen=True)
class Day15Dataset:
    catalog: Day15Catalog
    train_examples: tuple[Day15Example, ...]
    eval_examples: tuple[Day15Example, ...]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _make_feature_lookup(
    *,
    num_items: int,
    item_ids: Tensor,
    values: Tensor,
) -> Tensor:
    """Create a padded item-id lookup table.

    values: (N, D), item_ids usually 1..N
    returns: (num_items + 1, D), with row 0 = zeros
    """

    if values.ndim != 2:
        raise ValueError("values must be 2D")

    table = torch.zeros(num_items + 1, values.shape[1], dtype=values.dtype)
    table[item_ids.long()] = values
    return table


def generate_day15_dataset(
    *,
    num_users: int = 64,
    num_items: int = 240,
    num_categories: int = 12,
    num_brands: int = 16,
    num_price_buckets: int = 5,
    modality_dim: int = 16,
    train_examples: int = 4_000,
    eval_examples: int = 1_500,
    cold_item_fraction: float = 0.2,
    seed: int = 15,
) -> Day15Dataset:
    """Generate a controlled Day 15 synthetic dataset.

    Cold items are excluded from training examples and appear only in eval.
    Labels are generated from user preference × item semantics, with noise.
    """

    if not 0.0 < cold_item_fraction < 1.0:
        raise ValueError("cold_item_fraction must be in (0, 1)")
    if num_users <= 0 or num_items <= 1:
        raise ValueError("num_users and num_items must be positive")
    if train_examples <= 0 or eval_examples <= 0:
        raise ValueError("train_examples and eval_examples must be positive")

    rng = random.Random(seed)
    torch_gen = torch.Generator().manual_seed(seed)

    item_ids = torch.arange(1, num_items + 1, dtype=torch.long)

    category_by_item = torch.zeros(num_items + 1, dtype=torch.long)
    brand_by_item = torch.zeros(num_items + 1, dtype=torch.long)
    price_by_item = torch.zeros(num_items + 1, dtype=torch.long)

    category_by_item[1:] = torch.randint(
        low=0,
        high=num_categories,
        size=(num_items,),
        generator=torch_gen,
    )
    brand_by_item[1:] = torch.randint(
        low=0,
        high=num_brands,
        size=(num_items,),
        generator=torch_gen,
    )
    price_by_item[1:] = torch.randint(
        low=0,
        high=num_price_buckets,
        size=(num_items,),
        generator=torch_gen,
    )

    features = generate_synthetic_multimodal_item_features(
        item_ids=item_ids,
        category_ids=category_by_item[1:],
        brand_ids=brand_by_item[1:],
        price_bucket_ids=price_by_item[1:],
        latent_dim=modality_dim,
        modality_dim=modality_dim,
        noise_std=0.08,
        item_noise_std=0.08,
        seed=seed,
    )

    text_by_item = _make_feature_lookup(
        num_items=num_items,
        item_ids=features.item_ids,
        values=features.text,
    )
    image_by_item = _make_feature_lookup(
        num_items=num_items,
        item_ids=features.item_ids,
        values=features.image,
    )
    metadata_by_item = _make_feature_lookup(
        num_items=num_items,
        item_ids=features.item_ids,
        values=features.metadata,
    )
    fused_by_item = _make_feature_lookup(
        num_items=num_items,
        item_ids=features.item_ids,
        values=features.fused,
    )

    cold_count = max(1, int(num_items * cold_item_fraction))
    shuffled_items = list(range(1, num_items + 1))
    rng.shuffle(shuffled_items)

    cold_item_ids = frozenset(shuffled_items[:cold_count])
    warm_item_ids = tuple(item_id for item_id in range(1, num_items + 1) if item_id not in cold_item_ids)
    cold_item_tuple = tuple(sorted(cold_item_ids))

    # User preferences are created in the same semantic space as fused item vectors.
    user_semantic_pref = l2_normalize(
        torch.randn(num_users + 1, modality_dim, generator=torch_gen)
    )

    user_category_pref = torch.randn(num_users + 1, num_categories, generator=torch_gen) * 0.4
    user_brand_pref = torch.randn(num_users + 1, num_brands, generator=torch_gen) * 0.2
    user_price_pref = torch.randn(num_users + 1, num_price_buckets, generator=torch_gen) * 0.15

    def label_for(user_id: int, item_id: int) -> int:
        category_id = int(category_by_item[item_id].item())
        brand_id = int(brand_by_item[item_id].item())
        price_id = int(price_by_item[item_id].item())

        semantic_score = float(
            torch.dot(user_semantic_pref[user_id], fused_by_item[item_id]).item()
        )

        raw_score = (
            2.2 * semantic_score
            + float(user_category_pref[user_id, category_id].item())
            + float(user_brand_pref[user_id, brand_id].item())
            + float(user_price_pref[user_id, price_id].item())
            + rng.gauss(0.0, 0.25)
        )

        prob = _sigmoid(raw_score)
        return int(rng.random() < prob)

    def make_example(user_id: int, item_id: int, item_age: str) -> Day15Example:
        return Day15Example(
            user_id=user_id,
            item_id=item_id,
            category_id=int(category_by_item[item_id].item()),
            brand_id=int(brand_by_item[item_id].item()),
            price_bucket_id=int(price_by_item[item_id].item()),
            label=label_for(user_id, item_id),
            item_age=item_age,
        )

    train_rows: list[Day15Example] = []
    for _ in range(train_examples):
        user_id = rng.randint(1, num_users)
        item_id = rng.choice(warm_item_ids)
        train_rows.append(make_example(user_id, item_id, "warm"))

    eval_rows: list[Day15Example] = []
    for idx in range(eval_examples):
        user_id = rng.randint(1, num_users)

        if idx % 2 == 0:
            item_id = rng.choice(cold_item_tuple)
            item_age = "new"
        else:
            item_id = rng.choice(warm_item_ids)
            item_age = "warm"

        eval_rows.append(make_example(user_id, item_id, item_age))

    catalog = Day15Catalog(
        num_users=num_users,
        num_items=num_items,
        num_categories=num_categories,
        num_brands=num_brands,
        num_price_buckets=num_price_buckets,
        modality_dim=modality_dim,
        cold_item_ids=cold_item_ids,
        category_by_item=category_by_item,
        brand_by_item=brand_by_item,
        price_by_item=price_by_item,
        features=features,
        text_by_item=text_by_item,
        image_by_item=image_by_item,
        metadata_by_item=metadata_by_item,
        fused_by_item=fused_by_item,
    )

    return Day15Dataset(
        catalog=catalog,
        train_examples=tuple(train_rows),
        eval_examples=tuple(eval_rows),
    )


def build_user_positive_histories(
    examples: Sequence[Day15Example],
    *,
    max_history_len: int = 32,
) -> dict[int, list[int]]:
    """Build user histories from positive training interactions only."""

    if max_history_len <= 0:
        raise ValueError("max_history_len must be positive")

    histories: dict[int, list[int]] = defaultdict(list)

    for row in examples:
        if row.label == 1:
            histories[row.user_id].append(row.item_id)

    return {
        user_id: item_ids[-max_history_len:]
        for user_id, item_ids in histories.items()
    }


def tensorize_day15_examples(
    *,
    examples: Sequence[Day15Example],
    catalog: Day15Catalog,
    graph: I2IGraph | None,
    user_histories: Mapping[int, Sequence[int]] | None,
    device: torch.device | str = "cpu",
) -> dict[str, Tensor]:
    """Convert examples into tensors for Day15SemanticRanker."""

    if len(examples) == 0:
        raise ValueError("examples must be non-empty")

    device = torch.device(device)

    user_ids = torch.tensor([row.user_id for row in examples], dtype=torch.long, device=device)
    item_ids = torch.tensor([row.item_id for row in examples], dtype=torch.long, device=device)
    category_ids = torch.tensor([row.category_id for row in examples], dtype=torch.long, device=device)
    brand_ids = torch.tensor([row.brand_id for row in examples], dtype=torch.long, device=device)
    price_bucket_ids = torch.tensor(
        [row.price_bucket_id for row in examples],
        dtype=torch.long,
        device=device,
    )
    labels = torch.tensor([row.label for row in examples], dtype=torch.float32, device=device)

    text = catalog.text_by_item[item_ids.cpu()].to(device)
    image = catalog.image_by_item[item_ids.cpu()].to(device)
    metadata = catalog.metadata_by_item[item_ids.cpu()].to(device)

    if graph is not None and user_histories is not None:
        max_history_len = max((len(v) for v in user_histories.values()), default=1)
        history_tensor = torch.zeros(len(examples), max_history_len, dtype=torch.long)

        for row_idx, row in enumerate(examples):
            history = list(user_histories.get(row.user_id, ()))[:max_history_len]
            if history:
                history_tensor[row_idx, : len(history)] = torch.tensor(history, dtype=torch.long)

        i2i_score = batch_i2i_scores(
            candidate_item_ids=item_ids.cpu(),
            history_item_ids=history_tensor,
            graph=graph,
        ).to(device)
    else:
        i2i_score = torch.zeros(len(examples), dtype=torch.float32, device=device)

    return {
        "user_ids": user_ids,
        "item_ids": item_ids,
        "category_ids": category_ids,
        "brand_ids": brand_ids,
        "price_bucket_ids": price_bucket_ids,
        "text": text,
        "image": image,
        "metadata": metadata,
        "i2i_score": i2i_score,
        "labels": labels,
    }


def train_day15_ranker(
    model: Day15SemanticRanker,
    batch: Mapping[str, Tensor],
    *,
    epochs: int = 3,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 15,
) -> list[float]:
    """Train a Day 15 ranker with BCE loss."""

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    labels = batch["labels"]
    n = labels.shape[0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator(device=labels.device).manual_seed(seed)

    epoch_losses: list[float] = []

    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(n, generator=generator, device=labels.device)
        total_loss = 0.0
        total_count = 0

        for start in range(0, n, batch_size):
            idx = permutation[start : start + batch_size]
            mini = {key: value[idx] for key, value in batch.items() if key != "labels"}
            mini_labels = labels[idx]

            logits = model(**mini)
            loss = criterion(logits, mini_labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * mini_labels.numel()
            total_count += mini_labels.numel()

        epoch_losses.append(total_loss / total_count)

    return epoch_losses


@torch.no_grad()
def predict_day15_ranker(
    model: Day15SemanticRanker,
    batch: Mapping[str, Tensor],
) -> Tensor:
    model.eval()
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    return torch.sigmoid(model(**inputs))


def _safe_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(binary_auc(labels, scores))


def evaluate_day15_ranker(
    *,
    model: Day15SemanticRanker,
    batch: Mapping[str, Tensor],
    examples: Sequence[Day15Example],
) -> dict[str, float | None]:
    """Compute global, warm-item, and new-item AUC."""

    scores_t = predict_day15_ranker(model, batch).detach().cpu()
    scores = [float(x) for x in scores_t.tolist()]
    labels = [row.label for row in examples]

    metrics: dict[str, float | None] = {
        "auc_all": _safe_auc(labels, scores),
    }

    for item_age in ("warm", "new"):
        indices = [idx for idx, row in enumerate(examples) if row.item_age == item_age]
        age_labels = [labels[idx] for idx in indices]
        age_scores = [scores[idx] for idx in indices]
        metrics[f"auc_item_age_{item_age}"] = _safe_auc(age_labels, age_scores)

    return metrics


def make_day15_model(
    *,
    dataset: Day15Dataset,
    use_multimodal: bool,
    use_i2i: bool,
    use_basic_features: bool = False,
    id_emb_dim: int = 16,
    hidden_dim: int = 64,
) -> Day15SemanticRanker:
    catalog = dataset.catalog

    return Day15SemanticRanker(
        num_users=catalog.num_users,
        num_items=catalog.num_items,
        num_categories=catalog.num_categories,
        num_brands=catalog.num_brands,
        num_price_buckets=catalog.num_price_buckets,
        id_emb_dim=id_emb_dim,
        modality_dim=catalog.modality_dim,
        hidden_dim=hidden_dim,
        use_basic_features=use_basic_features,
        use_multimodal=use_multimodal,
        use_i2i=use_i2i,
    )


def run_day15_experiment(
    *,
    seed: int = 15,
    epochs: int = 3,
    device: str | torch.device | None = None,
) -> dict[str, dict[str, float | None]]:
    """Run ID-only vs multimodal vs multimodal+I2I comparison."""

    dataset = generate_day15_dataset(seed=seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    graph = build_i2i_graph(
        item_ids=dataset.catalog.features.item_ids,
        item_embeddings=dataset.catalog.features.fused,
        top_k=10,
    )
    histories = build_user_positive_histories(dataset.train_examples)

    train_batch = tensorize_day15_examples(
        examples=dataset.train_examples,
        catalog=dataset.catalog,
        graph=graph,
        user_histories=histories,
        device=device,
    )
    eval_batch = tensorize_day15_examples(
        examples=dataset.eval_examples,
        catalog=dataset.catalog,
        graph=graph,
        user_histories=histories,
        device=device,
    )

    configs = {
        "id_only": dict(use_multimodal=False, use_i2i=False),
        "multimodal": dict(use_multimodal=True, use_i2i=False),
        "multimodal_i2i": dict(use_multimodal=True, use_i2i=True),
    }

    results: dict[str, dict[str, float | None]] = {}

    for name, cfg in configs.items():
        torch.manual_seed(seed)

        model = make_day15_model(
            dataset=dataset,
            use_multimodal=cfg["use_multimodal"],
            use_i2i=cfg["use_i2i"],
        ).to(device)

        losses = train_day15_ranker(
            model,
            train_batch,
            epochs=epochs,
            seed=seed,
        )

        metrics = evaluate_day15_ranker(
            model=model,
            batch=eval_batch,
            examples=dataset.eval_examples,
        )
        metrics["final_train_loss"] = losses[-1]
        results[name] = metrics

    return results