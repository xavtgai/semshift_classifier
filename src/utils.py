from pathlib import Path
from typing import Iterable, List, Tuple
import random

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from pydantic_settings import BaseSettings
from sklearn.model_selection import train_test_split
from src.models import GlobalMaskedPooling
from src.dataset import ShiftDataset
from src.settings import InferenceSettings, InferenceServerSettings, TrainSettings
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer, MT5EncoderModel
from loguru import logger


def write_line_plot(data: Iterable, title: str, x_label: str, y_label: str, plot_path: Path) -> None:
    plt.clf()
    plt.plot(range(len(data)), data)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    plt.savefig(plot_path)


def iterate_by_batch_size(sources: Iterable, targets: Iterable, batch_size: int) -> Iterable:
    l = len(sources)
    for ndx in range(0, l, batch_size):
        yield sources[ndx : min(ndx + batch_size, l)], targets[ndx : min(ndx + batch_size, l)]


def average_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


def extract_e5_embeddings(input_texts: List[str], model: PreTrainedModel, tokenizer: PreTrainedTokenizer, pooling: GlobalMaskedPooling) -> torch.tensor:
    # batch_dict = tokenizer(input_texts, max_length=512, padding=True, truncation=True, return_tensors='pt')
    # with torch.no_grad():
    #     outputs = model(**batch_dict)
    #     embeddings = average_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
    #     embeddings = F.normalize(embeddings, p=2, dim=1)
    batch_dict = tokenizer(input_texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**batch_dict)
        embeddings = pooling(outputs.last_hidden_state, batch_dict['attention_mask'])
    return embeddings


def calculate_class_weight(marks: pd.Series) -> Tuple[float, float]:
    pos_weight = len(marks[marks == 0]) / len(marks)
    neg_weight = len(marks[marks == 1]) / len(marks)

    return neg_weight, pos_weight


def extract_shift_embeddings(
    experiment_settings: BaseSettings, sources: List, targets: List
) -> Tuple[torch.tensor, torch.tensor]:
    source_embeddings = []
    target_embeddings = []

    logger.info(f"Load model {experiment_settings.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(experiment_settings.base_model_path)
    # model = AutoModel.from_pretrained(experiment_settings.base_model_path, device_map=experiment_settings.device_map)
    model = MT5EncoderModel.from_pretrained(experiment_settings.base_model_path, device_map=experiment_settings.device_map)
    pooling = GlobalMaskedPooling()

    for source, target in tqdm(
        iterate_by_batch_size(sources, targets, experiment_settings.batch_size),
        total=len(sources) // experiment_settings.batch_size,
    ):
        source_embeddings.append(extract_e5_embeddings(source, model, tokenizer, pooling))
        target_embeddings.append(extract_e5_embeddings(target, model, tokenizer, pooling))

    return torch.cat(source_embeddings), torch.cat(target_embeddings)


def prepare_inference_data(inference_settings: InferenceSettings) -> Tuple[pd.DataFrame, DataLoader]:
    inference_data = pd.read_csv(inference_settings.inference_data_path)
    inference_data = inference_data.dropna(subset=['entry', 'main', 'second'])
    # inference_data['main'] = 'query: ' + inference_data['main']
    # inference_data['second'] = 'query: ' + inference_data['second']

    train_source_embeddings, train_target_embeddings = extract_shift_embeddings(
        inference_settings, inference_data['main'].tolist(), inference_data['second'].tolist()
    )
    shift_dataset = ShiftDataset(source=train_source_embeddings, target=train_target_embeddings, train=False)
    dataloader = DataLoader(shift_dataset, batch_size=inference_settings.batch_size)

    return inference_data, dataloader

def prepare_inference_server_data(inference_server_settings: InferenceServerSettings, sense_1, sense_2) -> DataLoader:
    if isinstance(sense_1, str) and isinstance(sense_2, str):
        # sense_1 = ['query: ' + sense_1]
        # sense_2 = ['query: ' + sense_2]
        sense_1 = [sense_1]
        sense_2 = [sense_2]
    else:
        # sense_1 = ['query: ' + s for s in sense_1]
        # sense_1 = ['query: ' + s for s in sense_2]
        sense_1 = [s for s in sense_1]
        sense_1 = [s for s in sense_2]

    train_source_embeddings, train_target_embeddings = extract_shift_embeddings(
        inference_server_settings, sense_1, sense_2
    )
    shift_dataset = ShiftDataset(source=train_source_embeddings, target=train_target_embeddings, train=False)
    dataloader = DataLoader(shift_dataset, batch_size=inference_server_settings.batch_size)

    return dataloader

def prepare_training_data(experiment_settings: TrainSettings) -> ...:
    df = pd.read_csv(experiment_settings.train_data_path)

    df['mark'] = (df['good'] > df['bad']).astype(int)

    # Perform augmentations with permutations
    df_augmentations = df.copy()
    df_augmentations['target'], df_augmentations['source'] = df_augmentations['source'], df_augmentations['target']
    df = pd.concat([df, df_augmentations])

    # df.sample(len(df))
    df.sample(1000)

    # for e5 encoder
    # df['source'] = 'query: ' + df['source']
    # df['target'] = 'query: ' + df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        df[['source', 'target']], df['mark'], test_size=0.1, random_state=42
    )

    class_weight = calculate_class_weight(y_train)

    train_source_embeddings, train_target_embeddings = extract_shift_embeddings(
        experiment_settings, X_train['source'].tolist(), X_train['target'].tolist()
    )
    test_source_embeddings, test_target_embeddings = extract_shift_embeddings(
        experiment_settings, X_test['source'].tolist(), X_test['target'].tolist()
    )

    # torch.save(train_source_embeddings, 'saved_embeddings/train_source.pt')
    # torch.save(test_source_embeddings, 'saved_embeddings/test_source.pt')
    # torch.save(train_target_embeddings, 'saved_embeddings/train_target.pt')
    # torch.save(test_target_embeddings, 'saved_embeddings/test_target.pt')

    train_shift_dataset = ShiftDataset(train_source_embeddings, train_target_embeddings, y_train.tolist())
    test_shift_dataset = ShiftDataset(test_source_embeddings, test_target_embeddings, y_test.tolist())

    train_dataloader = DataLoader(train_shift_dataset, batch_size=experiment_settings.batch_size, shuffle=True)
    test_dataloader = DataLoader(test_shift_dataset, batch_size=experiment_settings.batch_size)

    return (
        train_dataloader,
        test_dataloader,
        class_weight,
    )  # TODO: Do not return class_weight right here, move to another func
