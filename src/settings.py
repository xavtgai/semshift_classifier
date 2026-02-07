from pathlib import Path

from pydantic_settings import BaseSettings


class TrainSettings(BaseSettings):
    train_data_path: Path = Path('data/markup_1712.csv')
    # base_model_path = 'intfloat/multilingual-e5-base'
    base_model_path: str = 'bigscience/mt0-small'
    device_map: str = 'auto'
    batch_size: int = 32
    trained_model_dir: Path = Path('checkpoints_with_augmentations')
    trained_model_name: str = 'classifier_with_augmentations'
    test_size: float = 0.1
    learning_rate: float = 1e-3
    num_training_epochs: int = 25
    save_best_model: bool = True  # TODO: use this arg
    device: str = 'cpu'
    save_embeddings_dir: str = 'saved_embeddings'


class InferenceSettings(BaseSettings):
    inference_data_path: Path = Path('data/polysemy.gz')
    processed_data_path: Path = Path('data/inference_processed.gz')
    base_model_path: str = 'intfloat/multilingual-e5-base'
    classifier_checkpoint_path: Path = Path('checkpoints/classifier.pt')
    batch_size: int = 32
    device_map: str = 'auto'


class InferenceServerSettings(BaseSettings):
    # classifier_checkpoint_path: Path = Path('checkpoints/classifier.pt')
    classifier_checkpoint_path: Path = Path('checkpoints/mt0_checkpoints/best_model.pth')

    # base_model_path: Path = Path('intfloat/multilingual-e5-base')
    base_model_path: str = 'bigscience/mt0-small'
    batch_size: int = 32
    device_map: str = 'auto'
