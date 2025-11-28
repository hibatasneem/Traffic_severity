"""Run the full pipeline:
1. Load raw CSV from config.RAW_DATA_PATH
2. Preprocess and save processed numpy archive
3. Train models and pick best by CV f1_macro
4. Evaluate on test set and save model + artifacts
"""
from src import config
from src.data_preprocessing import load_data, preprocess
from src.model_training import train_and_select
from src.model_evaluation import evaluate
from src.utils import save_model
import joblib, os

def main():
    print('Loading data from', config.RAW_DATA_PATH)
    df = load_data(config.RAW_DATA_PATH)
    print('Preprocessing...')
    X, y, preprocessor, le = preprocess(df, save_path=os.path.join(os.path.dirname(config.RAW_DATA_PATH), '..', 'processed', 'processed_data.npz'))
    print('Training...')
    model, cv_results, test_f1, report, split_info = train_and_select(X, y)
    print('CV results:', cv_results)
    print('Test F1 (macro):', test_f1)
    print('Classification report:\n', report)
    # save artifacts
    os.makedirs(os.path.join(os.path.dirname(config.RAW_DATA_PATH), '..', 'models'), exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    joblib.dump(le, config.LABEL_ENCODER_PATH)
    print('Saved model to', config.MODEL_PATH)
    print('Saved label encoder to', config.LABEL_ENCODER_PATH)

if __name__ == '__main__':
    main()