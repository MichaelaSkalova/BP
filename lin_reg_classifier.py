import numpy as np
from scipy.sparse import csr_matrix, hstack     # type: ignore
from sklearn.decomposition import IncrementalPCA    # type: ignore
import matplotlib.pyplot as plt
from pathlib import Path
import datetime


class LinRegClassifier():

    BATCH_SIZE = 512
    PCA_BATCH_SIZE = 128
    DEFAULT_RNG = 0

    def __init__(self, train_dataset, test_dataset, name="default", mode="base", epochs=500):
        self.name = name
        self.epochs = epochs
        self.train = train_dataset
        self.test = test_dataset
        self.mode = mode

        self.theta = None
        self.cost_history = []

        self.train_labels_bin = None
        self.test_labels_bin = None
        self.get_labels_bin()

        self.cost_history_path = None
        self.classification_path = None
        self.log_path = None
        self.get_paths()


    def get_paths(self):
        now = datetime.datetime.now()
        timemark = now.strftime("%y%m%d-%H%M")

        PROJECT_DIR = Path(__file__).resolve().parent
        BASE_DIR = PROJECT_DIR.parent
        DATA_DIR = BASE_DIR / "local/LinReg"

        LOG_DIR = DATA_DIR / "logs"
        LOG_DIR = LOG_DIR / self.name
        Path.mkdir(LOG_DIR, exist_ok=True)

        COST_DIR = DATA_DIR / "cost_history_all"
        COST_DIR = COST_DIR / self.name
        Path.mkdir(COST_DIR, exist_ok=True)

        CLASSIF_DIR = DATA_DIR / "classification_all"
        CLASSIF_DIR = CLASSIF_DIR / self.name
        Path.mkdir(CLASSIF_DIR, exist_ok=True)

        cost_path = COST_DIR / f"costHist_{self.mode}_{self.epochs}_({timemark})"
        classif_path = CLASSIF_DIR / f"classif_{self.mode}_{self.epochs}_({timemark})"
        log_path = LOG_DIR / f"log_{self.mode}_{self.epochs}_({timemark})"

        Path.mkdir(cost_path, exist_ok=True)
        Path.mkdir(classif_path, exist_ok=True)
        Path.mkdir(log_path, exist_ok=True)

        self.cost_history_path = cost_path
        self.classification_path = classif_path
        self.log_path = log_path

    def get_labels_bin(self):
        self.train_labels_bin = np.where(np.asarray(self.train.labels) == "normal", 0, 1).astype(int)
        self.test_labels_bin = np.where(np.asarray(self.test.labels) == "normal", 0, 1).astype(int)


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
        epoch_number=None,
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
            batch = dataset.read_X_batch(start, end, self.mode)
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
            batch = self.train.read_X_batch(start, end, self.mode)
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

        for epoch in range(self.epochs):
            rng.shuffle(batch_starts)

            for start in batch_starts:
                end = min(start + self.BATCH_SIZE, self.train.adata.n_obs)
                batch = self.train.read_X_batch(start, end, self.mode)
                batch = batch.tocsr(copy=False).astype(np.float32)
                batch_labels = self.train_labels_bin[start:end]

                self.sgd_train(
                    batch,
                    batch_labels,
                    epochs=1,
                    batch_size=128,
                    rng=rng,
                    epoch_number=epoch + 1,
                )

            self.cost_history.append(self._training_cost())

            try:
                self._write_theta_log(epoch+1)
                self._write_cost_log(epoch+1)
            except:
                print(f"Writing logs failed.")
    
            print(
                f"Epoch {epoch + 1}/{self.epochs}, "
                f"cost: {self.cost_history[-1]:.6f}"
            )
            self.visualise_cost_history(f"{self.cost_history_path}/{epoch}")
        print("Finished training.")

    def _write_cost_log(self, epoch_number=None):
        cost_path = self.log_path / "cost.txt"
        with open(cost_path, "w", encoding="utf-8") as f:
            epoch_label = epoch_number if epoch_number is not None else "unknown"
            f.write(f"Epoch: {epoch_label}\n")
            np.savetxt(f, np.asarray(self.cost_history), fmt="%.9g")
            f.write("\n")

    def _write_theta_log(self, epoch_number=None):
        theta_path = self.log_path / "theta.txt"
        with open(theta_path, "w", encoding="utf-8") as f:
            epoch_label = epoch_number if epoch_number is not None else "unknown"
            f.write(f"Epoch: {epoch_label}\n")
            np.savetxt(f, np.asarray(self.theta).reshape(-1, 1), fmt="%.9g")
            f.write("\n")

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
            batch = self.train.read_X_batch(start, end, self.mode)
            pca.partial_fit(batch.toarray())

        def transform(dataset):
            coordinates = []
            for start in range(0, dataset.adata.n_obs, self.PCA_BATCH_SIZE):
                end = min(start + self.PCA_BATCH_SIZE, dataset.adata.n_obs)
                batch = dataset.read_X_batch(start, end, self.mode)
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

    def final_eval(self, train_predictions, test_predictions):
        corr_train = sum(train_predictions == self.train_labels_bin)
        corr_test = sum(test_predictions == self.test_labels_bin)
        print(f"Correct train: {corr_train}/{len(train_predictions)} ({corr_train/len(train_predictions)})")
        print(f"Correct test: {corr_test}/{len(test_predictions)} ({corr_test/len(test_predictions)})")

        cl_n_train = sum(train_predictions == 0)
        cl_n_test = sum(test_predictions == 0)
        real_n_train = sum(self.train_labels_bin == 0)
        real_n_test = sum(self.test_labels_bin == 0)

        cl_d_train = sum(train_predictions == 1)
        cl_d_test = sum(test_predictions == 1)
        real_d_train = sum(self.train_labels_bin == 1)
        real_d_test = sum(self.test_labels_bin == 1)

        print(f"TRAIN: Classified as normal: {cl_n_train}, (real {real_n_train})")
        print(f"TRAIN: Classified as disease: {cl_d_train}, (real {real_d_train})")
        print(f"TEST: Classified as normal: {cl_n_test}, (real {real_n_test})")
        print(f"TEST: Classified as disease: {cl_d_test}, (real {real_d_test})")

        return {
            "correct_train": corr_train,
            "correct_test": corr_test,
            "classified_normal_train": cl_n_train,
            "classified_disease_train": cl_d_train,
            "classified_normal_test": cl_n_test,
            "classified_disease_test": cl_d_test,
            "real_normal_train": real_n_train,
            "real_disease_train": real_d_train,
            "real_normal_test": real_n_test,
            "real_disease_test": real_d_test
        }

    def write_log(self, eval_dict):
        info_path = self.log_path / "info.txt"

        title = f"========\nDATASET: {self.name}\n=========="
        info = f"\nEPOCHS: {self.epochs}"\
                f"\nTraining amount: {len(self.train_labels_bin)},"\
                f" normal amount: {sum(self.train_labels_bin == 0)},"\
                f" disease amount: {sum(self.train_labels_bin == 1)}"\
                f"\nTesting amount: {len(self.test_labels_bin)},"\
                f" normal amount: {sum(self.test_labels_bin == 0)},"\
                f" disease amount: {sum(self.test_labels_bin == 1)}"\
                f"\n=========="

        paths = f"\nCost history graphs: {self.cost_history_path},"\
                f"\nClassification graphs: {self.classification_path}"\
                f"\n=========="

        corr_train = eval_dict["correct_train"]
        corr_test = eval_dict["correct_test"]
        cl_n_train = eval_dict["classified_normal_train"]
        cl_d_train = eval_dict["classified_disease_train"]
        cl_n_test = eval_dict["classified_normal_test"]
        cl_d_test = eval_dict["classified_disease_test"]
        real_n_train = eval_dict["real_normal_train"]
        real_d_train = eval_dict["real_disease_train"]
        real_n_test = eval_dict["real_normal_test"]
        real_d_test = eval_dict["real_disease_test"]

        train_total = len(self.train_labels_bin)
        test_total = len(self.test_labels_bin)

        class_info = (
            f"\nCorrect train: {corr_train}/{train_total} ({corr_train/train_total})\n"
            f"Correct test: {corr_test}/{test_total} ({corr_test/test_total})\n"
            f"TRAIN: Classified as normal: {cl_n_train}, (real {real_n_train})\n"
            f"TRAIN: Classified as disease: {cl_d_train}, (real {real_d_train})\n"
            f"TEST: Classified as normal: {cl_n_test}, (real {real_n_test})\n"
            f"TEST: Classified as disease: {cl_d_test}, (real {real_d_test})"
        )

        # print(class_info)

        with open(info_path, "w", encoding="utf-8") as f:
            f.write(title)
            f.write(info)
            f.write(paths)
            f.write(class_info)

    def run(self):
        self.train_sgd()
        self.visualise_cost_history(
            f"{self.cost_history_path}/finished",
            block=False
        )

        train_pca, test_pca = self.pca()
        train_predictions = self.classify_training()
        self.visualise_classification(
            train_pca,
            train_predictions,
            self.train_labels_bin,
            "Training data classification",
            f"{self.classification_path}/train",
            block=False
        )

        test_predictions = self.classify_testing()
        self.visualise_classification(
            test_pca,
            test_predictions,
            self.test_labels_bin,
            "Testing data classification",
            f"{self.classification_path}/test",
            block=False
        )

        eval_dict = self.final_eval(train_predictions, test_predictions)
        self.write_log(eval_dict)


