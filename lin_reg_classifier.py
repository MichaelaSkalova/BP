import numpy as np
from scipy.sparse import csr_matrix, hstack     # type: ignore
from sklearn.decomposition import IncrementalPCA    # type: ignore
import matplotlib.pyplot as plt


class LinRegClassifier():

    BATCH_SIZE = 512
    PCA_BATCH_SIZE = 128
    TRAINING_EPOCHS = 500
    DEFAULT_RNG = 20

    COST_HISTORY = "cost_history_500_2"
    CLASSIFICATION = "classification_history_500"

    def __init__(self, train_dataset, test_dataset, epochs=512):
        self.training_epochs = epochs
        self.train = train_dataset
        self.test = test_dataset

        self.theta = None
        self.cost_history = []

        self.train_labels_bin = None
        self.test_labels_bin = None
        self.get_labels_bin()

        self.cost_history_path = None
        self.classification_path = None

    # @staticmethod
    # def change_labels_to_numbers(labels):
    #     return np.where(np.asarray(labels) == "normal", 0, 1).astype(int)

    def get_labels_bin(self):
        self.train_labels_bin = np.where(np.asarray(self.train.labels) == "normal", 0, 1).astype(int)
        self.test_labels_bin = np.where(np.asarray(self.test.labels) == "normal", 0, 1).astype(int)

        # self.train_labels_bin = self.change_labels_to_numbers(self.train.labels)
        # self.test_labels_bin = self.change_labels_to_numbers(self.test.labels)

        for name, labels in (
            ("Training", self.train_labels_bin),
            ("Testing", self.test_labels_bin),
        ):
            normal_count = np.count_nonzero(labels == 0)
            print(f"{name} normal: {normal_count}/{len(labels)}")
            print(f"{name} diseased: {len(labels) - normal_count}/{len(labels)}")

    @staticmethod
    def _add_bias(data):
        bias = csr_matrix(np.ones((data.shape[0], 1), dtype=np.float32))
        return hstack((bias, data), format="csr")

    def sgd_train(
        self,
        X,
        y,
        learning_rate=0.01,
        epochs=1,
        batch_size=128,
        rng=None,
    ):
        random_generator = rng if rng is not None else np.random.default_rng()
        m = X.shape[0]
        if m == 0:
            raise ValueError("Cannot train on an empty batch.")
        if len(y) != m:
            raise ValueError("The number of labels must match the number of rows.")

        X_bias = self._add_bias(X)
        y = np.asarray(y, dtype=np.float32)

        if self.theta is None:
            self.theta = np.zeros((X_bias.shape[1], 1), dtype=np.float32)
        elif self.theta.shape[0] != X_bias.shape[1]:
            raise ValueError("Training data has a different number of features.")

        max_row_norm_squared = float(np.asarray(X_bias.multiply(X_bias).sum(axis=1)).max())
        step_size = min(learning_rate, 1 / (2 * max_row_norm_squared))
        
        cost_history = []

        for _ in range(epochs):
            indices = random_generator.permutation(m)

            for start in range(0, m, batch_size):
                batch_indices = indices[start:start + batch_size]
                X_batch = X_bias[batch_indices]
                y_batch = y[batch_indices].reshape(-1, 1)

                gradients = (
                    2 / len(y_batch)
                    * X_batch.T.dot(X_batch.dot(self.theta) - y_batch)
                )
                self.theta -= step_size * gradients

            predictions = X_bias.dot(self.theta).ravel()
            cost_history.append(float(np.mean((predictions - y) ** 2)))

        return self.theta, cost_history

    def lin_reg(self, data):
        if self.theta is None:
            raise ValueError("The classifier must be trained before making predictions.")

        return self._add_bias(data).dot(self.theta).ravel()

    def _classify(self, dataset):
        scores = []

        for start in range(0, dataset.adata.n_obs, self.BATCH_SIZE):
            end = min(start + self.BATCH_SIZE, dataset.adata.n_obs)
            batch = dataset.read_batch(start, end)
            batch = batch.tocsr(copy=False).astype(np.float32)
            scores.append(self.lin_reg(batch))

        if not scores:
            return np.empty(0, dtype=int)
        return (np.concatenate(scores) >= 0.5).astype(int)

    def classify_training(self):
        return self._classify(self.train)

    def classify_testing(self):
        return self._classify(self.test)

    def _training_cost(self):
        squared_error_sum = 0.0
        n_obs = self.train.adata.n_obs

        for start in range(0, n_obs, self.BATCH_SIZE):
            end = min(start + self.BATCH_SIZE, n_obs)
            batch = self.train.read_batch(start, end)
            batch = batch.tocsr(copy=False).astype(np.float32)
            predictions = self.lin_reg(batch)
            targets = self.train_labels_bin[start:end]
            squared_error_sum += float(np.sum((predictions - targets) ** 2))

        return squared_error_sum / n_obs

    def train_sgd(self):
        if self.train.adata.n_obs == 0:
            raise ValueError("Cannot train on an empty training dataset.")

        rng = np.random.default_rng(self.DEFAULT_RNG)
        batch_starts = list(range(0, self.train.adata.n_obs, self.BATCH_SIZE))
        self.cost_history = []

        for epoch in range(self.TRAINING_EPOCHS):
            rng.shuffle(batch_starts)

            for start in batch_starts:
                end = min(start + self.BATCH_SIZE, self.train.adata.n_obs)
                batch = self.train.read_batch(start, end)
                batch = batch.tocsr(copy=False).astype(np.float32)
                batch_labels = self.train_labels_bin[start:end]

                self.sgd_train(
                    batch,
                    batch_labels,
                    epochs=1,
                    batch_size=128,
                    rng=rng,
                )

            self.cost_history.append(self._training_cost())
            print(
                f"Epoch {epoch + 1}/{self.TRAINING_EPOCHS}, "
                f"cost: {self.cost_history[-1]:.6f}"
            )
            self.visualise_cost_history(f"{self.COST_HISTORY}/{epoch}")
        print("Finished training.")

    def pca(self):
        n_obs = self.train.adata.n_obs
        n_features = self.train.adata.n_vars
        if n_obs < 2 or n_features < 2:
            raise ValueError("PCA visualisation requires at least two cells and features.")

        pca = IncrementalPCA(n_components=2, batch_size=self.PCA_BATCH_SIZE)
        for start in range(0, n_obs, self.PCA_BATCH_SIZE):
            end = min(start + self.PCA_BATCH_SIZE, n_obs)
            if end - start < 2:
                start = max(0, end - 2)
            batch = self.train.read_batch(start, end)
            pca.partial_fit(batch.toarray())

        def transform(dataset):
            coordinates = []
            for start in range(0, dataset.adata.n_obs, self.PCA_BATCH_SIZE):
                end = min(start + self.PCA_BATCH_SIZE, dataset.adata.n_obs)
                batch = dataset.read_batch(start, end)
                coordinates.append(pca.transform(batch.toarray()))
            if not coordinates:
                return np.empty((0, 2))
            return np.concatenate(coordinates, axis=0)

        return transform(self.train), transform(self.test)

    def visualise_classification(
        self, pca_data, predicted_labels, true_labels, title, path, block=False
    ):
        correct = predicted_labels == true_labels
        figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
        axes[0].scatter(
            pca_data[correct, 0],
            pca_data[correct, 1],
            color="green",
            s=8,
            label="Correct",
            rasterized=True,
        )
        axes[0].scatter(
            pca_data[~correct, 0],
            pca_data[~correct, 1],
            color="red",
            s=8,
            label="Incorrect",
            rasterized=True,
        )
        axes[0].set_title(f"{title}: correctness")
        axes[0].set_xlabel("Principal component 1")
        axes[0].set_ylabel("Principal component 2")
        axes[0].legend()

        for label, color in ((0, "blue"), (1, "orange")):
            label_mask = true_labels == label
            axes[1].scatter(
                pca_data[label_mask, 0],
                pca_data[label_mask, 1],
                color=color,
                s=8,
                label=f"Label {label}",
                rasterized=True,
            )
        axes[1].set_title(f"{title}: true labels")
        axes[1].set_xlabel("Principal component 1")
        axes[1].legend()

        figure.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        # plt.show(block=block)

    def visualise_cost_history(self, path, block=False):
        plt.figure()
        plt.plot(
            range(1, len(self.cost_history) + 1),
            self.cost_history,
            marker="o",
        )
        plt.title("Training cost history")
        plt.xlabel("Epoch")
        plt.ylabel("Mean squared error")
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        # plt.show(block=block)

    def run(self):
        self.train_sgd()
        self.visualise_cost_history(
            f"{self.COST_HISTORY}/finished",
            block=False
        )

        train_pca, test_pca = self.pca()
        train_predictions = self.classify_training()
        self.visualise_classification(
            train_pca,
            train_predictions,
            self.train_labels_bin,
            "Training data classification",
            f"{self.CLASSIFICATION}/train",
            block=False
        )

        test_predictions = self.classify_testing()
        self.visualise_classification(
            test_pca,
            test_predictions,
            self.test_labels_bin,
            "Testing data classification",
            f"{self.CLASSIFICATION}/test",
            block=False
        )

        correct_train = sum(train_predictions == self.train_labels_bin)
        correct_test = sum(test_predictions == self.test_labels_bin)
        print(f"Correct train: {correct_train}/{len(train_predictions)} ({correct_train/len(train_predictions)})")
        print(f"Correct test: {correct_test}/{len(test_predictions)} ({correct_test/len(test_predictions)})")

        classified_normal_train = sum(train_predictions == 0)
        classified_normal_test = sum(test_predictions == 0)
        real_normal_train = sum(self.train_labels_bin == 0)
        real_normal_test = sum(self.test_labels_bin == 0)

        classified_disease_train = sum(train_predictions == 1)
        classified_disease_test = sum(test_predictions == 1)
        real_disease_train = sum(self.train_labels_bin == 1)
        real_disease_test = sum(self.test_labels_bin == 1)

        print(f"TRAIN: Classified as normal: {classified_normal_train}, (real {real_normal_train})")
        print(f"TRAIN: Classified as disease: {classified_disease_train}, (real {real_disease_train})")
        print(f"TEST: Classified as normal: {classified_normal_test}, (real {real_normal_test})")
        print(f"TEST: Classified as disease: {classified_disease_test}, (real {real_disease_test})")


