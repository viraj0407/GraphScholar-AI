
import torch
import torch.nn as nn


class FeatureEncoder(nn.Module):

    def __init__(
        self,
        input_dim,
        embedding_dim=64,
        dropout=0.5
    ):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Linear(
                input_dim,
                embedding_dim
            ),

            nn.LayerNorm(embedding_dim),

            nn.ReLU(),

            nn.Dropout(dropout)

        )

    def forward(self, x):

        return self.encoder(x)


class MultiDatasetEncoder(nn.Module):

    def __init__(
        self,
        feature_dims,
        embedding_dim=64,
        dropout=0.5
    ):

        super().__init__()

        self.embedding_dim = embedding_dim

        self.encoders = nn.ModuleDict({

            name: FeatureEncoder(
                input_dim=input_dim,
                embedding_dim=embedding_dim,
                dropout=dropout
            )

            for name, input_dim
            in feature_dims.items()

        })

    def forward(self, features, metadata):

        embeddings = []

        # Preserve global node ordering
        ordered_names = sorted(
            metadata,
            key=lambda name:
                metadata[name]["start_node"]
        )

        for name in ordered_names:

            x = features[name]

            encoded = self.encoders[name](x)

            embeddings.append(encoded)

        return torch.cat(
            embeddings,
            dim=0
        )
