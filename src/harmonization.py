from pathlib import Path
import torch
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import CCA
from src.autoencoder import DeepAutoencoderHarmonizer


class SignalHarmonizer:
    def __init__(self, method: str = "none", cca_components: int = 10,
                 config: dict = None):
        assert method in ["none", "regression", "cca", "deep_autoencoder"]
        self.method = method
        self.cca_components = cca_components
        self.model = None
        self.config = config or {}

    def fit(self, X_source, X_target=None):
        if self.method == "none":
            return

        if self.method == "regression":
            self.model = Ridge().fit(X_source, X_target)

        elif self.method == "cca":
            self.model = CCA(n_components=self.cca_components).fit(X_source, X_target)

        elif self.method == "deep_autoencoder":
            print("🧠 Using Deep Autoencoder Harmonization")

            # Load hyperparameters from config
            ae_config = self.config.get("harmonization", {}).get("deep_autoencoder", {})
            latent_dim = ae_config.get("latent_dim", 32)
            epochs = ae_config.get("epochs", 100)
            lr = ae_config.get("lr", 1e-3)
            batch_size = ae_config.get("batch_size", 16)
            device = "cuda" if torch.cuda.is_available() else "cpu"

            cache_name = f"dae_lat{latent_dim}_ep{epochs}_lr{lr}_bs{batch_size}.joblib"
            cache_path = Path("models") / cache_name

            self.model = DeepAutoencoderHarmonizer(
                latent_dim=latent_dim,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                device=device
            )

            if cache_path.exists():
                print(f"📦 Loading cached autoencoder from {cache_path}")
                self.model.load(cache_path)
            else:
                print("🔁 Training deep autoencoder harmonizer...")
                self.model.fit(X_source, X_target)
                self.model.save(cache_path)

    def transform(self, X, domain="source"):
        if self.method == "none":
            return X

        if self.method == "regression":
            return self.model.predict(X) if domain == "source" else X

        if self.method == "cca":
            return self.model.transform(X, X)[0 if domain == "source" else 1]

        if self.method == "deep_autoencoder":
            return self.model.transform(X, domain=domain)
