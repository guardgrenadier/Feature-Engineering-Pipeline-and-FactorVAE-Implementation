import argparse
import sys
import os
import importlib

# 将项目根目录加入 Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.dataset_engine import FeatureProcessor

def main():
    parser = argparse.ArgumentParser(description="Deep Learning Feature Processor")
    parser.add_argument("--model", type=str, default="FactorVAE", help="Model directory name (e.g. FactorVAE, GRU)")
    parser.add_argument("--start", type=int, required=True, help="Start year (e.g. 2020)")
    parser.add_argument("--end", type=int, required=True, help="End year (e.g. 2024)")
    
    args = parser.parse_args()
    
    # 1. 动态加载模型配置
    # 约定：配置文件必须位于 {model}/model_config.py
    try:
        config_module_name = f"{args.model}.model_config"
        model_config = importlib.import_module(config_module_name)
    except ImportError:
        print(f"Error: Could not find configuration for model '{args.model}' at '{args.model}/model_config.py'.")
        sys.exit(1)

    # 2. 运行特征处理 (L2 -> L3)
    start_year = args.start
    end_year = args.end
    
    print(f"\n=== Running Feature Pipeline for {args.model} ({start_year} - {end_year}) ===")
    processor = FeatureProcessor(model_config)
    processor.run_pipeline(start_year, end_year)
    
    print(f"\n[Done] Processed features are saved in L3 under '{model_config.MODEL_NAME}' subdirectory.")
    print(f"You can now use '{args.model}/model/make_cross_section_dataset.py' to build HDF5 tensors.")

if __name__ == "__main__":
    main()


# python scripts/build_model_dataset.py --model FactorVAE --start 2023 --end 2024