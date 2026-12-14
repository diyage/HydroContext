from neuralhydrology.datasetzoo import Config, CamelsUS, CamelsGB, CamelsAUS, CamelsBR, CamelsCL, CamelsDE
import torch
import numpy as np


def get_adaptive_dataset_class(cfg: Config):
    if cfg.dataset.lower() == "self_camels_us":
        Dataset = CamelsUS
  
    elif cfg.dataset.lower() == "self_camels_gb":
        Dataset = CamelsGB
  
    elif cfg.dataset.lower() == "self_camels_aus":
        Dataset = CamelsAUS

    elif cfg.dataset.lower() == "self_camels_br":
        Dataset = CamelsBR
  
    elif cfg.dataset.lower() == "self_camels_cl":
        Dataset = CamelsCL

    elif cfg.dataset.lower() == "self_camels_de":
        Dataset = CamelsDE  
    else:
        raise NotImplementedError(f"No dataset class implemented for dataset {cfg.dataset}")
    
    class SelfDataset(Dataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.basin_coordinates = self.scaler["local_xarray_feature_scale"]["basin"].values.tolist()
            xarray_feature_center_df = self.scaler["xarray_feature_center"].to_array(name="feature_center").to_dataframe().T.reset_index(drop=True)
            self.x_d_center_global = torch.tensor(xarray_feature_center_df[self.cfg.dynamic_inputs].values[0], dtype=torch.float32)

            xarray_feature_scale_df = self.scaler["xarray_feature_scale"].to_array(name="feature_scale").to_dataframe().T.reset_index(drop=True)
            self.x_d_scale_global = torch.tensor(xarray_feature_scale_df[self.cfg.dynamic_inputs].values[0], dtype=torch.float32)
            
            self.y_center_global = xarray_feature_center_df[self.cfg.target_variables].values.item()
            self.y_scale_global = xarray_feature_scale_df[self.cfg.target_variables].values.item()

            self.x_d_center_local_record = []
            self.x_d_scale_local_record = []
            self.y_center_local_record = []
            self.y_scale_local_record = []
            
            for basin in self.basin_coordinates:
                local_xarray_feature_center_df = self.scaler["local_xarray_feature_center"].sel(basin=basin).to_array(name="feature_center").to_dataframe().T.iloc[1:].reset_index(drop=True)
                x_d_center_local = local_xarray_feature_center_df[self.cfg.dynamic_inputs].values.astype(np.float32)
                self.x_d_center_local_record.append(torch.from_numpy(x_d_center_local))
                assert not torch.isnan(self.x_d_center_local_record[-1].mean())
                local_xarray_feature_scale_df = self.scaler["local_xarray_feature_scale"].sel(basin=basin).to_array(name="feature_scale").to_dataframe().T.iloc[1:].reset_index(drop=True)
                x_d_scale_local = local_xarray_feature_scale_df[self.cfg.dynamic_inputs].values.astype(np.float32)
                self.x_d_scale_local_record.append(torch.from_numpy(x_d_scale_local))
                assert not torch.isnan(self.x_d_scale_local_record[-1].mean())
                y_center_local = local_xarray_feature_center_df[self.cfg.target_variables].values.astype(np.float32).item()
                y_scale_local = local_xarray_feature_scale_df[self.cfg.target_variables].values.astype(np.float32).item()

                if np.isnan(y_center_local):
                    self.y_center_local_record.append(self.y_center_global)
                else:
                    self.y_center_local_record.append(y_center_local)

                if np.isnan(y_scale_local):
                    self.y_scale_local_record.append(self.y_scale_global)
                else:
                    self.y_scale_local_record.append(y_scale_local)
        
            self.local_info = {
                "x_d_center_global": self.x_d_center_global,
                "x_d_scale_global": self.x_d_scale_global,
                "x_d_center_local": torch.cat(self.x_d_center_local_record, dim=0),
                "x_d_scale_local": torch.cat(self.x_d_scale_local_record, dim=0),
                "y_center_local": torch.tensor(self.y_center_local_record, dtype=torch.float32),
                "y_scale_local": torch.tensor(self.y_scale_local_record, dtype=torch.float32),
                "y_center_global": torch.tensor(self.y_center_global, dtype=torch.float32),
                "y_scale_global": torch.tensor(self.y_scale_global, dtype=torch.float32),
            }

        def _load_data(self):
            # load attributes first to sanity-check those features before doing the compute expensive time series loading
            self._load_combined_attributes()

            xr = self._load_or_create_xarray_dataset()

            if self.cfg.loss.lower() in ['nse', 'weightednse']:
                # get the std of the discharge for each basin, which is needed for the (weighted) NSE loss.
                self._calculate_per_basin_std(xr)

            if self._compute_scaler:
                # get feature-wise center and scale values for the feature normalization
                self._setup_normalization(xr)

            self.scaler["local_xarray_feature_scale"] = xr.std(dim='date', skipna=True)
            self.scaler["local_xarray_feature_center"] = xr.mean(dim='date', skipna=True)

            # normalization
            # xr = (xr - self.scaler["xarray_feature_center"]) / self.scaler["xarray_feature_scale"]

            self._create_lookup_table(xr)

        def __getitem__(self, item):
            basin, _ = self.lookup_table[item]
            res = super().__getitem__(item)
            assert basin in self.basin_coordinates
            basin_ind = self.basin_coordinates.index(basin)
            res['basin_ind'] = torch.tensor(basin_ind, dtype=torch.long)
            return res
        
    return SelfDataset
