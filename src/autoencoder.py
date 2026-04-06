import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import Dataset
import joblib


class DeepAutoencoderHarmonizer:
    def __init__(self, latent_dim=32, epochs=100, lr=1e-3, batch_size=16, device="cpu"):
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.encoder = None
        self.decoder = None

    def _build_model(self, input_dim):
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

        # NOW move to device and cast dtype properly
        self.encoder.to(device=self.device, dtype=torch.float32)
        self.decoder.to(device=self.device, dtype=torch.float32)

    def fit(self, X1, X2):
        X1 = torch.tensor(X1, dtype=torch.float32)
        X2 = torch.tensor(X2, dtype=torch.float32)

        self._build_model(X1.shape[1])
        optimizer = optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.lr)
        criterion = nn.MSELoss()

        dataset = TensorDataset(X1, X2)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.encoder.train()
        self.decoder.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_X1, batch_X2 in loader:
                batch_X1 = batch_X1.to(self.device)
                batch_X2 = batch_X2.to(self.device)
                optimizer.zero_grad()
                z1 = self.encoder(batch_X1)
                z2 = self.encoder(batch_X2)
                recon1 = self.decoder(z1)
                recon2 = self.decoder(z2)
                loss = criterion(recon1, batch_X1) + criterion(recon2, batch_X2) + \
                       0.1 * nn.functional.mse_loss(z1, z2)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss = {total_loss:.4f}")

    def transform(self, X, domain="source"):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        self.encoder.eval()
        self.decoder.eval()
        with torch.no_grad():
            z = self.encoder(X_tensor)
            recon = self.decoder(z)
        return recon.cpu().numpy()

    def save(self, path):
        joblib.dump({
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "latent_dim": self.latent_dim,
            "input_dim": self.encoder[0].in_features
        }, path)

    def load(self, path):
        state = joblib.load(path)
        self._build_model(state["input_dim"])
        self.encoder.load_state_dict(state["encoder"])
        self.decoder.load_state_dict(state["decoder"])
        self.encoder.to(self.device)
        self.decoder.to(self.device)


class SpectroscopyPairedDataset(Dataset):
    def __init__(self, df1, df2):
        """
        Constructs a paired dataset using SampleID as the key.
        Assumes both dataframes contain 'SampleID' and 'Signal'.
        """
        self.pairs = []
        df1_map = {sid: sig for sid, sig in zip(df1["SampleID"], df1["Signal"])}
        df2_map = {sid: sig for sid, sig in zip(df2["SampleID"], df2["Signal"])}

        common_ids = sorted(set(df1_map.keys()) & set(df2_map.keys()))
        for sid in common_ids:
            x1 = torch.tensor(df1_map[sid], dtype=torch.float32)
            x2 = torch.tensor(df2_map[sid], dtype=torch.float32)
            self.pairs.append((x1, x2))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]