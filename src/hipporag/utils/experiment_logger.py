import os
import json
import logging
from datetime import datetime
import numpy as np

class ExperimentLogger:
    SUMMARY_HEADERS = [
        "exp_name", "timestamp", "dataset", "rerank_type", 
        "alpha", "use_context_filtering", "qa_top_k", "F1", "EM"
    ]

    def __init__(self, base_dir="outputs", dataset="unknown", rerank_type="unknown", exp_dir=None):
        if exp_dir:
            self.exp_dir = exp_dir
            # Extract timestamp from folder name if possible, otherwise use current
            folder_name = os.path.basename(exp_dir)
            if "_" in folder_name and len(folder_name.split("_")[0]) == 13: # YYYYMMDD_HHMM
                self.timestamp = folder_name.split("_")[0]
            else:
                self.timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        else:
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            self.exp_dir = os.path.join(base_dir, f"{self.timestamp}_{dataset}_{rerank_type}")
            
        os.makedirs(self.exp_dir, exist_ok=True)
        self._setup_logging()
    
    def _setup_logging(self):
        # Allow root logger to output to log.txt inside the experiment directory
        log_file = os.path.join(self.exp_dir, "log.txt")
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        logging.getLogger().addHandler(file_handler)
        logging.getLogger().setLevel(logging.INFO)
        logging.info(f"Experiment Directory Created: {self.exp_dir}")

    def get_save_dir(self):
        return self.exp_dir

    def save_config(self, args, runtime_config):
        config_data = {
            "cli_args": vars(args) if hasattr(args, '__dict__') else args,
            "runtime_config": vars(runtime_config) if hasattr(runtime_config, '__dict__') else runtime_config
        }
        with open(os.path.join(self.exp_dir, "config.json"), "w") as f:
            json.dump(config_data, f, indent=4, default=str)
            
    def save_metrics(self, metrics):
        with open(os.path.join(self.exp_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)
            
    def save_predictions(self, predictions, limit=None):
        with open(os.path.join(self.exp_dir, "predictions.json"), "w") as f:
            data_to_save = predictions[:limit] if limit is not None else predictions
            json.dump(data_to_save, f, indent=4)
            
    def log_rerank_debug(self, query: str, candidates: int, scores: np.ndarray, name="CE Scores"):
        """Optional debugging logs for reranking scores"""
        if len(scores) == 0:
            logging.info(f"[DEBUG RERANK] Query: '{query[:50]}...' | 0 candidates.")
            return
        min_v, max_v, mean_v = float(np.min(scores)), float(np.max(scores)), float(np.mean(scores))
        logging.info(f"[DEBUG RERANK] Query: '{query[:50]}...' | Candidates: {candidates} | {name}: min={min_v:.4f}, max={max_v:.4f}, mean={mean_v:.4f}")

    def _get_config_val(self, key, cfg, cli, default="N/A"):
        if isinstance(cfg, dict) and key in cfg and cfg[key] is not None: return cfg[key]
        if hasattr(cfg, key) and getattr(cfg, key) is not None: return getattr(cfg, key)
        if isinstance(cli, dict) and key in cli and cli[key] is not None: return cli[key]
        if hasattr(cli, key) and getattr(cli, key) is not None: return getattr(cli, key)
        return default

    def _extract_metric(self, metrics_dict, possible_keys, default="N/A"):
        for k in possible_keys:
            if k in metrics_dict:
                return metrics_dict[k]
        return default

    def save_summary_row(self, args, runtime_config, metrics):
        import csv
        summary_path = os.path.join("outputs", "summary.csv")
        file_exists = os.path.isfile(summary_path)
        
        cfg = vars(runtime_config) if hasattr(runtime_config, '__dict__') else runtime_config
        cli = vars(args) if hasattr(args, '__dict__') else args
        
        qa = metrics.get('qa_metrics', {})
        f1 = self._extract_metric(qa, ['F1 Score', 'F1', 'f1'])
        em = self._extract_metric(qa, ['ExactMatch', 'EM', 'em', 'exact_match'])
        
        alpha = self._get_config_val("CE_ALPHA", cfg, cli, default=None)
        if alpha is None:
            alpha = self._get_config_val("alpha", cfg, cli, default=os.environ.get("CE_ALPHA", "N/A"))

        rerank_type = self._get_config_val("rerank_model_type", cfg, cli, default=None)
        if rerank_type is None or rerank_type == "N/A":
            rerank_type = self._get_config_val("rerank_type", cfg, cli)
            
        row_data = {
            "exp_name": os.path.basename(self.exp_dir),
            "timestamp": self.timestamp,
            "dataset": self._get_config_val("dataset", cfg, cli),
            "rerank_type": rerank_type,
            "alpha": alpha,
            "use_context_filtering": self._get_config_val("use_context_filtering", cfg, cli),
            "qa_top_k": self._get_config_val("qa_top_k", cfg, cli),
            "F1": f1,
            "EM": em
        }
        
        # Ensure only keys present in our static schema are passed
        final_row = {k: row_data.get(k, "N/A") for k in self.SUMMARY_HEADERS}
        
        with open(summary_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.SUMMARY_HEADERS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(final_row)
        logging.info(f"Appended experiment summary to {summary_path}")
