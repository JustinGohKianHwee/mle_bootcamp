import torch

from bootcamp.experiment.day15_multimodal_i2i import (
    build_user_positive_histories,
    evaluate_day15_ranker,
    generate_day15_dataset,
    make_day15_model,
    run_day15_experiment,
    tensorize_day15_examples,
    train_day15_ranker,
)
from bootcamp.features.i2i_graph import build_i2i_graph


def test_generate_day15_dataset_holds_out_cold_items_from_train() -> None:
    dataset = generate_day15_dataset(
        num_users=8,
        num_items=40,
        train_examples=200,
        eval_examples=100,
        cold_item_fraction=0.25,
        seed=123,
    )

    cold_items = dataset.catalog.cold_item_ids

    train_item_ids = {row.item_id for row in dataset.train_examples}
    eval_new_item_ids = {row.item_id for row in dataset.eval_examples if row.item_age == "new"}

    assert train_item_ids.isdisjoint(cold_items)
    assert eval_new_item_ids
    assert eval_new_item_ids.issubset(cold_items)


def test_day15_tensorize_examples_shapes() -> None:
    dataset = generate_day15_dataset(
        num_users=8,
        num_items=40,
        train_examples=200,
        eval_examples=100,
        modality_dim=8,
        seed=123,
    )

    graph = build_i2i_graph(
        item_ids=dataset.catalog.features.item_ids,
        item_embeddings=dataset.catalog.features.fused,
        top_k=5,
    )
    histories = build_user_positive_histories(dataset.train_examples)

    batch = tensorize_day15_examples(
        examples=dataset.train_examples[:32],
        catalog=dataset.catalog,
        graph=graph,
        user_histories=histories,
    )

    assert batch["user_ids"].shape == (32,)
    assert batch["item_ids"].shape == (32,)
    assert batch["text"].shape == (32, 8)
    assert batch["image"].shape == (32, 8)
    assert batch["metadata"].shape == (32, 8)
    assert batch["i2i_score"].shape == (32,)
    assert batch["labels"].shape == (32,)
    assert torch.isfinite(batch["text"]).all()
    assert torch.isfinite(batch["i2i_score"]).all()


def test_train_and_evaluate_day15_ranker_smoke() -> None:
    dataset = generate_day15_dataset(
        num_users=12,
        num_items=60,
        train_examples=512,
        eval_examples=256,
        modality_dim=8,
        seed=123,
    )

    graph = build_i2i_graph(
        item_ids=dataset.catalog.features.item_ids,
        item_embeddings=dataset.catalog.features.fused,
        top_k=5,
    )
    histories = build_user_positive_histories(dataset.train_examples)

    train_batch = tensorize_day15_examples(
        examples=dataset.train_examples,
        catalog=dataset.catalog,
        graph=graph,
        user_histories=histories,
    )
    eval_batch = tensorize_day15_examples(
        examples=dataset.eval_examples,
        catalog=dataset.catalog,
        graph=graph,
        user_histories=histories,
    )

    model = make_day15_model(
        dataset=dataset,
        use_multimodal=True,
        use_i2i=True,
        id_emb_dim=8,
        hidden_dim=16,
    )

    losses = train_day15_ranker(
        model,
        train_batch,
        epochs=1,
        batch_size=128,
        lr=1e-3,
    )

    metrics = evaluate_day15_ranker(
        model=model,
        batch=eval_batch,
        examples=dataset.eval_examples,
    )

    assert len(losses) == 1
    assert losses[0] > 0
    assert metrics["auc_all"] is None or 0.0 <= metrics["auc_all"] <= 1.0
    assert metrics["auc_item_age_warm"] is None or 0.0 <= metrics["auc_item_age_warm"] <= 1.0
    assert metrics["auc_item_age_new"] is None or 0.0 <= metrics["auc_item_age_new"] <= 1.0


def test_run_day15_experiment_returns_three_model_variants() -> None:
    results = run_day15_experiment(
        seed=123,
        epochs=1,
        device="cpu",
    )

    assert set(results.keys()) == {
        "id_only",
        "multimodal",
        "multimodal_i2i",
    }

    for metrics in results.values():
        assert "auc_all" in metrics
        assert "auc_item_age_warm" in metrics
        assert "auc_item_age_new" in metrics
        assert "final_train_loss" in metrics
        assert metrics["final_train_loss"] is not None
        assert metrics["final_train_loss"] > 0