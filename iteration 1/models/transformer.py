import torch
import torch.nn as nn


class TransformerBranch(nn.Module):
    def __init__(
        self,
        input_dim=1280,
        embed_dim=256,
        num_heads=8,
        num_layers=2
    ):
        super().__init__()

        self.embedding = nn.Linear(input_dim, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, x):

        x = self.embedding(x)

        x = self.transformer(x)

        return x.mean(dim=1)


if __name__ == "__main__":

    model = TransformerBranch()

    dummy = torch.randn(4, 10, 1280)

    output = model(dummy)

    print("Input:", dummy.shape)
    print("Output:", output.shape)