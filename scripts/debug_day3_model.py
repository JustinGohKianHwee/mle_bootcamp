import torch

from bootcamp.models.transformer import SequentialTransformerRecommender


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Torch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Selected device:", device)

    if torch.cuda.is_available():
        print("CUDA version:", torch.version.cuda)
        print("GPU name:", torch.cuda.get_device_name(0))

    model = SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=10,
        num_layers=2,
        dropout=0.0,
        padding_idx=0,
    ).to(device)

    print("\nTotal trainable params:", count_params(model))

    print("\nParameter details:")
    for name, param in model.named_parameters():
        print(
            f"{name:45s} "
            f"shape={tuple(param.shape)!s:18s} "
            f"params={param.numel():6d} "
            f"device={param.device}"
        )

    item_ids = torch.tensor(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 0],
        ],
        device=device,
    )

    logits = model(item_ids)

    print("\nInput device:", item_ids.device)
    print("Output shape:", logits.shape)
    print("Output device:", logits.device)

    assert next(model.parameters()).device.type == device.type
    assert item_ids.device.type == device.type
    assert logits.device.type == device.type


if __name__ == "__main__":
    main()