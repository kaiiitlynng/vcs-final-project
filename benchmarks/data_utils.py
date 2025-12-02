#!/usr/bin/env python3
"""
Data preparation utilities for benchmarking.
Provides functions to load and prepare datasets for CLIP/VeCLIP benchmarks.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
from typing import List, Dict, Any, Optional
from datasets import load_dataset


class SimpleImageTextDataset(Dataset):
    """Simple dataset wrapper for image-text pairs."""

    def __init__(self, data: List[Dict[str, Any]]):
        """
        Args:
            data: List of dictionaries with 'image' and 'text' keys
        """
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def prepare_coco_dataset(num_samples: int = 1000, split: str = 'train') -> List[Dict[str, Any]]:
    """
    Prepare COCO dataset for benchmarking.

    Args:
        num_samples: Number of samples to load
        split: Dataset split ('train', 'validation', 'test')

    Returns:
        List of dictionaries with 'image' and 'text' keys
    """
    print(f"Loading COCO dataset ({num_samples} samples from {split} split)...")

    try:
        # Use detection-datasets/coco which is accessible
        dataset = load_dataset('detection-datasets/coco', split=f'{split}[:{num_samples}]')

        data = []
        categories = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
            'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
            'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
            'cow', 'elephant', 'bear', 'zebra', 'giraffe'
        ]

        for item in dataset:
            # This COCO format has 'objects' with category IDs
            # Generate a caption from the objects detected
            if 'objects' in item and 'category' in item['objects']:
                category_ids = item['objects']['category']
                if category_ids:
                    # Use first category ID to create caption
                    category_id = category_ids[0] if isinstance(category_ids, list) else category_ids
                    # Map to category name (simplified)
                    category = categories[category_id % len(categories)]
                    caption = f"A photo of a {category}"
                else:
                    caption = "A photo"
            else:
                caption = "A photo"

            data.append({
                'image': item['image'],
                'text': caption
            })

        print(f"✓ Loaded {len(data)} COCO samples")
        return data

    except Exception as e:
        print(f"Warning: Could not load COCO dataset: {e}")
        print("Falling back to synthetic data...")
        return prepare_synthetic_dataset(num_samples)


def prepare_flickr30k_dataset(num_samples: int = 1000) -> List[Dict[str, Any]]:
    """
    Prepare Flickr30k dataset for benchmarking.

    Args:
        num_samples: Number of samples to load

    Returns:
        List of dictionaries with 'image' and 'text' keys
    """
    print(f"Loading Flickr30k dataset ({num_samples} samples)...")

    try:
        dataset = load_dataset('nlphuji/flickr30k', split=f'test[:{num_samples}]')

        data = []
        for item in dataset:
            # Flickr30k has multiple captions, use the first one
            caption = item['caption'][0] if isinstance(item['caption'], list) else item['caption']

            data.append({
                'image': item['image'],
                'text': caption
            })

        print(f"✓ Loaded {len(data)} Flickr30k samples")
        return data

    except Exception as e:
        print(f"Warning: Could not load Flickr30k dataset: {e}")
        print("Falling back to synthetic data...")
        return prepare_synthetic_dataset(num_samples)


def prepare_synthetic_dataset(num_samples: int = 1000, image_size: int = 224) -> List[Dict[str, Any]]:
    """
    Prepare synthetic dataset for controlled benchmarking.

    Args:
        num_samples: Number of samples to generate
        image_size: Size of square images

    Returns:
        List of dictionaries with 'image' and 'text' keys
    """
    print(f"Generating {num_samples} synthetic samples ({image_size}x{image_size})...")

    data = []
    categories = [
        'dog', 'cat', 'car', 'building', 'tree', 'person', 'flower', 'mountain',
        'ocean', 'sky', 'food', 'bird', 'bicycle', 'computer', 'book'
    ]

    for i in range(num_samples):
        # Generate random image
        img_array = np.random.randint(0, 255, (image_size, image_size, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)

        # Generate caption
        category = categories[i % len(categories)]
        text = f"A photo of a {category}"

        data.append({
            'image': img,
            'text': text
        })

    print(f"✓ Generated {len(data)} synthetic samples")
    return data


def prepare_imagenet_style_dataset(num_samples: int = 1000) -> List[Dict[str, Any]]:
    """
    Prepare ImageNet-style dataset with classification prompts.

    Args:
        num_samples: Number of samples to generate

    Returns:
        List of dictionaries with 'image' and 'text' keys
    """
    print(f"Generating {num_samples} ImageNet-style samples...")

    # Common ImageNet classes
    classes = [
        'golden retriever', 'tabby cat', 'sports car', 'coffee mug', 'laptop computer',
        'accordion', 'airplane', 'ambulance', 'basketball', 'bicycle', 'bookshelf',
        'bottle', 'bridge', 'butterfly', 'castle', 'chair', 'church', 'fire truck',
        'fountain', 'guitar', 'hammer', 'lighthouse', 'motorcycle', 'mountain bike',
        'notebook', 'orange', 'parachute', 'penguin', 'pizza', 'radio telescope',
        'sailing ship', 'scoreboard', 'scuba diver', 'skateboard', 'snowmobile',
        'soccer ball', 'space shuttle', 'spider web', 'street sign', 'swimming pool',
        'telescope', 'tennis ball', 'tiger', 'toaster', 'tractor', 'traffic light',
        'train', 'umbrella', 'violin', 'volcano', 'windmill', 'zebra'
    ]

    data = []
    for i in range(num_samples):
        # Generate random image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)

        # Generate classification prompt
        class_name = classes[i % len(classes)]
        text = f"a photo of a {class_name}"

        data.append({
            'image': img,
            'text': text
        })

    print(f"✓ Generated {len(data)} ImageNet-style samples")
    return data


def create_dataloader(
    data: List[Dict[str, Any]],
    batch_size: int = 8,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create DataLoader from prepared data.

    Args:
        data: List of image-text pairs
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory (faster GPU transfer)

    Returns:
        DataLoader instance
    """
    dataset = SimpleImageTextDataset(data)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=custom_collate_fn
    )


def custom_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function to handle image-text pairs.

    Args:
        batch: List of samples from dataset

    Returns:
        Batched dictionary
    """
    images = [item['image'] for item in batch]
    texts = [item['text'] for item in batch]

    return {
        'image': images,
        'text': texts
    }


def prepare_dataset(
    dataset_name: str = 'synthetic',
    num_samples: int = 1000,
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Unified function to prepare any dataset.

    Args:
        dataset_name: Name of dataset ('coco', 'flickr30k', 'synthetic', 'imagenet')
        num_samples: Number of samples
        **kwargs: Additional arguments passed to specific dataset functions

    Returns:
        List of image-text pairs
    """
    dataset_name = dataset_name.lower()

    if dataset_name == 'coco':
        return prepare_coco_dataset(num_samples, **kwargs)
    elif dataset_name == 'flickr30k':
        return prepare_flickr30k_dataset(num_samples)
    elif dataset_name == 'imagenet':
        return prepare_imagenet_style_dataset(num_samples)
    elif dataset_name == 'synthetic':
        return prepare_synthetic_dataset(num_samples, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from: coco, flickr30k, imagenet, synthetic")


def create_variable_length_text_samples(
    base_data: List[Dict[str, Any]],
    text_lengths: List[int] = [10, 30, 50, 77]
) -> Dict[int, List[Dict[str, Any]]]:
    """
    Create samples with varying text lengths for sequence length analysis.

    Args:
        base_data: Base dataset
        text_lengths: List of desired text lengths (in tokens approximately)

    Returns:
        Dictionary mapping text length to data samples
    """
    print("Creating variable-length text samples...")

    # Common words to extend captions
    filler_words = [
        'beautiful', 'amazing', 'wonderful', 'stunning', 'incredible',
        'magnificent', 'gorgeous', 'lovely', 'fantastic', 'excellent',
        'remarkable', 'extraordinary', 'spectacular', 'impressive', 'striking'
    ]

    length_samples = {}

    for target_length in text_lengths:
        samples = []

        for item in base_data:
            original_text = item['text']
            words = original_text.split()

            # Extend or truncate to target length
            if len(words) < target_length:
                # Extend with filler words
                while len(words) < target_length:
                    words.append(np.random.choice(filler_words))
            else:
                # Truncate
                words = words[:target_length]

            new_text = ' '.join(words)

            samples.append({
                'image': item['image'],
                'text': new_text
            })

        length_samples[target_length] = samples
        print(f"  Created {len(samples)} samples with ~{target_length} tokens")

    return length_samples


def get_dataset_stats(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Get statistics about a dataset.

    Args:
        data: List of image-text pairs

    Returns:
        Dictionary with dataset statistics
    """
    text_lengths = [len(item['text'].split()) for item in data]

    stats = {
        'num_samples': len(data),
        'avg_text_length_words': np.mean(text_lengths),
        'min_text_length_words': np.min(text_lengths),
        'max_text_length_words': np.max(text_lengths),
        'std_text_length_words': np.std(text_lengths)
    }

    # Check image sizes if they're PIL images
    if data and isinstance(data[0]['image'], Image.Image):
        image_sizes = [img['image'].size for img in data[:100]]  # Sample first 100
        stats['common_image_sizes'] = list(set(image_sizes))

    return stats
