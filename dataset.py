import anndata as ad    # type: ignore
import numpy as np
from analyzer import Analyzer
from pathlib import Path 
import shutil
import h5py # type: ignore
from scipy.sparse import csr_matrix # type: ignore
import numpy as np


class Dataset():

    RANDOM_STATE = 42
    BATCH_SIZE = 512

    def __init__(self, path, name="default"):
        self.name = name
        self.path = path
        self.original_path = path

        self.adata = self.__load_adata()
        self.analysis = Analyzer(self)

        # self.data = self.adata.X
        # self.log1p_data = None

        if not "log1p" in self.adata.layers.keys():
            self.add_log1p()

        self.labels = None
        self.labels_dict = None
        self.get_labels()

        self.train = None
        self.test = None

    def __load_adata(self):
        adata = ad.read_h5ad(self.path, backed="r")
        return adata

    def add_log1p(self):
        print("Adding log1p.")

        n_cells = self.adata.n_obs
        # new_file = Path("E:/BP/RADC_Cohort_logs.h5ad")
        
        new_file = Path(str(self.path).replace(".h5ad", "_logs.h5ad"))
        temp_file = new_file.with_suffix(".tmp.h5ad")

        shutil.copy2(self.path, temp_file)

        with h5py.File(temp_file, "r+") as f:
            layers = f.require_group("layers")
            layer = layers.create_group("log1p")

            nnz = 0
            initialized = False

            for start in range(0, n_cells, self.BATCH_SIZE):
                end = min(start + self.BATCH_SIZE, n_cells)
                X = csr_matrix(self.read_X_batch(start, end).copy())
                X.sum_duplicates()
                X.sort_indices()

                if not np.issubdtype(X.dtype, np.floating):
                    X = X.astype(np.float64)

                X.data = np.log1p(X.data)

                if not initialized:
                    data_ds = layer.create_dataset(
                        "data",
                        shape=(0,),
                        maxshape=(None,),
                        dtype=X.data.dtype,
                        chunks=True
                    )

                    indices_ds = layer.create_dataset(
                        "indices",
                        shape=(0,),
                        maxshape=(None,),
                        dtype=np.int64,
                        chunks=True
                    )

                    indptr_ds = layer.create_dataset(
                        "indptr",
                        shape=(n_cells + 1,),
                        dtype=np.int64
                    )

                    indptr_ds[0] = 0
                    initialized = True

                batch_nnz = X.nnz

                data_ds.resize((nnz + batch_nnz,))
                indices_ds.resize((nnz + batch_nnz,))

                data_ds[nnz:nnz + batch_nnz] = X.data
                indices_ds[nnz:nnz + batch_nnz] = X.indices.astype(np.int64)
                
                indptr_ds[start + 1: end + 1] = X.indptr[1:].astype(np.int64) + nnz
                nnz += batch_nnz
                del X

            layer.attrs["encoding-type"] = "csr_matrix"
            layer.attrs["encoding-version"] = "0.1.0"
            layer.attrs["shape"] = (n_cells, self.adata.n_vars)
        
        temp_file.replace(new_file)
        print(f"Log1p finished! Saved to {new_file}")

        self.path = new_file
        self.adata = self.__load_adata()
        self.analysis = Analyzer(self)

    def restore_original(self):
        self.path = self.original_path
        self.adata = self.__load_adata()
        self.analysis = Analyzer(self)

    def read_X_batch(self, start, end, mode="base"):
        if mode == "base":
            X_batch = self.adata.X[start:end]
            # print("Getting base data")

        elif mode == "log1p":
            try:
                X_batch = self.adata.layers["log1p"][start:end]
                # print("Getting log1p data")
            except:
                raise BaseException("Can't get log1p data.")

        else:
            raise ValueError("Invalid LinReg mode.")

        return X_batch.tocsr(copy=False)

    def adata_batch_to_memory(self, start, end):
        adata_batch = self.adata[start:end, :].to_memory()
        return adata_batch

    def keep_diseases(self, keep_diseases):
        print("Running keep_diseases...")

        all_indices = []

        for disease in keep_diseases:
            positions = np.flatnonzero(self.analysis.cell_diseases == disease)

            if positions.size == 0:
                continue

            all_indices.extend(positions.tolist())

        cell_indices = np.sort(np.asarray(all_indices, dtype=np.int64))
        print(f"Keeping {len(cell_indices):,}/{self.adata.n_obs:,} cells.")

        new_path = str(self.path).replace(".h5ad", "_D.h5ad")
        self.adata = self.adata[cell_indices].copy(new_path)
        self.path = new_path
        self.analysis = Analyzer(self)
        # self.all_paths.append(new_path)

    def variable_percentile_subset(self, percentile):
        print("Running variable_percentile_subset...")
        sums = np.zeros(self.adata.n_vars, dtype=np.float64)
        sum_squares = np.zeros(self.adata.n_vars, dtype=np.float64)
        n_cells = self.adata.n_obs

        for start in range(0, n_cells, self.BATCH_SIZE):
            end = min(start + self.BATCH_SIZE, n_cells)

            X_batch = self.read_X_batch(start, end)

            sums += np.asarray(X_batch.sum(axis=0)).ravel()
            sum_squares += np.asarray(X_batch.multiply(X_batch).sum(axis=0)).ravel()

        means = sums / n_cells
        mean_squares = sum_squares / n_cells

        variances = np.maximum(mean_squares - means**2, 0)
        cutoff = np.quantile(variances, 1 - percentile)
        var_mask = variances >= cutoff

        print(f"Keeping {var_mask.sum():,}/{self.adata.n_vars} genes.")

        new_path = str(self.path).replace(".h5ad", "_HV.h5ad")
        self.adata = self.adata[:, var_mask].copy(new_path)
        self.path = new_path
        self.analysis = Analyzer(self)
        # self.all_paths.append(new_path)

    def train_test_split(self):
        pass

    def get_labels(self):
        print("Running get_labels...")
        labels_dict = dict()
        labels = list()

        for i in range(self.adata.n_obs):
            label = self.adata.obs["disease"].iloc[i]

            if label not in labels_dict.keys():
                labels_dict[label] = list()

            labels_dict[label].append(i)
            labels.append(label)

        self.labels_dict = labels_dict
        self.labels = np.asarray(labels)


    def split(self, percent):
        print("Running split...")

        self.get_labels()
        rng = np.random.default_rng(self.RANDOM_STATE)
        test_inds_all = []

        for _, inds in self.labels_dict.items():
            inds = np.asarray(inds, dtype=np.int32)
            test_len = int(len(inds) * percent)
            test_inds = rng.choice(inds, size=test_len, replace=False)
            test_inds_all.extend(test_inds.tolist())

        test_inds_all = np.asarray(sorted(test_inds_all), dtype=np.int32)
        train_inds_all = np.setdiff1d(np.arange(self.adata.X.shape[0], dtype=np.int32), test_inds_all)

        train_path = str(self.path).replace(".h5ad", "_train.h5ad")
        test_path = str(self.path).replace(".h5ad", "_test.h5ad")

        self.adata[train_inds_all].copy(train_path)
        train_dataset = Dataset(train_path, f"{self.name}_train")
        train_dataset.get_labels()

        self.adata[test_inds_all].copy(test_path)
        test_dataset = Dataset(test_path, f"{self.name}_test")
        test_dataset.get_labels()

        self.train = train_dataset
        self.test = test_dataset

        return train_dataset, test_dataset

    def prepare_all(self, keep_diseases=None, percentile=1, test_percent=1):
        print("Running prepare_all...")
        if not keep_diseases == None:
            self.keep_diseases(keep_diseases)

        if not percentile == 1:
            self.variable_percentile_subset(percentile)

        if not test_percent == 1:
            self.split(test_percent)
            return self.train, self.test