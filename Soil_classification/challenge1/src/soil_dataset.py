import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import pandas as pd

class SoilDataset(Dataset):
    def __init__(self, df, image_dir, transform=None, label_map=None, is_test=False):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform
        self.is_test = is_test
        
        # Validate DataFrame columns
        if 'image_id' not in self.df.columns:
            raise ValueError("DataFrame must contain 'image_id' column.")
        
        # Initialize label_map: only needed for training/validation
        if self.is_test:
            self.label_map = label_map  # Not used in test mode, but can be set for consistency
        else:
            if 'soil_type' not in self.df.columns:
                raise ValueError("Column 'soil_type' must be present in DataFrame for training/validation dataset.")
            if label_map is None:
                # Create label map from unique soil types in the DataFrame
                unique_labels = self.df['soil_type'].dropna().unique()
                if len(unique_labels) == 0:
                    raise ValueError("No valid labels found in 'soil_type' column.")
                self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
                print(f"Created label_map: {self.label_map}")  # Debug print
            else:
                self.label_map = label_map
                print(f"Using provided label_map: {self.label_map}")  # Debug print

        # Log the dataset mode and DataFrame columns for debugging
        print(f"Dataset initialized with is_test={self.is_test}, label_map={self.label_map}")
        print(f"DataFrame columns: {list(self.df.columns)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Get image path
        img_name = self.df.iloc[idx]['image_id']
        img_path = os.path.join(self.image_dir, img_name)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise ValueError(f"Failed to load image {img_path}: {str(e)}")

        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)

        # For test set, return image and image name without accessing labels
        if self.is_test:
            print(f"Test mode: Returning image and img_name for {img_name}")  # Debug print
            return image, img_name

        # For training/validation set, return image and label index
        if self.label_map is None:
            raise ValueError("label_map is None for training/validation dataset.")
        
        # Access label (already validated in __init__ that 'soil_type' exists)
        label = self.df.iloc[idx]['soil_type']
        
        # Check for missing or invalid label
        if label is None or pd.isna(label):
            raise ValueError(f"Missing or invalid label for sample at index {idx} (image: {img_name}).")
        
        # Map label to index
        if label not in self.label_map:
            raise ValueError(f"Label '{label}' not found in label_map: {self.label_map}")
        label_idx = self.label_map[label]
        
        print(f"Training mode: Returning image and label_idx {label_idx} for {img_name}")  # Debug print
        return image, label_idx