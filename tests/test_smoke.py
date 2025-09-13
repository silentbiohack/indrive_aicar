"""Smoke tests for AiCAR project.

Quick tests to verify basic functionality of all components.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import torch
import numpy as np
from PIL import Image

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    import config
    from model import ModelFactory, MultiTaskClassificationHead
    from data_prep import CarDataset, DataPreprocessor, PrivacyProtector
    from train import Trainer, MetricsTracker, EarlyStopping
    from evaluate import ModelEvaluator
    from infer import CarStatePredictor
except ImportError as e:
    print(f"Warning: Could not import all modules: {e}")
    print("Some tests may be skipped")


class TestSmokeConfig(unittest.TestCase):
    """Test configuration module."""
    
    def test_config_imports(self):
        """Test that config module can be imported and has required attributes."""
        self.assertTrue(hasattr(config, 'PROJECT_ROOT'))
        self.assertTrue(hasattr(config, 'DATA_CONFIG'))
        self.assertTrue(hasattr(config, 'MODEL_CONFIG'))
        self.assertTrue(hasattr(config, 'TRAINING_CONFIG'))
        self.assertTrue(hasattr(config, 'CLASS_LABELS'))
    
    def test_class_labels_structure(self):
        """Test that class labels have correct structure."""
        labels = config.CLASS_LABELS
        self.assertIn('cleanliness', labels)
        self.assertIn('integrity', labels)
        
        # Check cleanliness labels
        cleanliness_labels = labels['cleanliness']
        self.assertIn('clean', cleanliness_labels)
        self.assertIn('dirty', cleanliness_labels)
        
        # Check integrity labels
        integrity_labels = labels['integrity']
        self.assertIn('intact', integrity_labels)
        self.assertIn('damaged', integrity_labels)
    
    def test_paths_exist(self):
        """Test that configured paths exist or can be created."""
        # Project root should exist
        self.assertTrue(os.path.exists(config.PROJECT_ROOT))
        
        # Data directories should be creatable
        data_dir = config.DATA_CONFIG['local_data_dir']
        os.makedirs(data_dir, exist_ok=True)
        self.assertTrue(os.path.exists(data_dir))


class TestSmokeModel(unittest.TestCase):
    """Test model components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cpu')  # Use CPU for tests
        self.batch_size = 2
        self.num_classes = {
            'cleanliness': len(config.CLASS_LABELS['cleanliness']),
            'integrity': len(config.CLASS_LABELS['integrity'])
        }
    
    def test_multi_task_head_creation(self):
        """Test multi-task classification head creation."""
        head = MultiTaskClassificationHead(
            in_features=512,
            num_classes=self.num_classes
        )
        
        self.assertIsInstance(head, torch.nn.Module)
        self.assertIn('cleanliness', head.heads)
        self.assertIn('integrity', head.heads)
    
    def test_multi_task_head_forward(self):
        """Test forward pass through multi-task head."""
        head = MultiTaskClassificationHead(
            in_features=512,
            num_classes=self.num_classes
        )
        
        # Create dummy input
        x = torch.randn(self.batch_size, 512)
        
        # Forward pass
        outputs = head(x)
        
        self.assertIn('cleanliness', outputs)
        self.assertIn('integrity', outputs)
        self.assertEqual(outputs['cleanliness'].shape, (self.batch_size, self.num_classes['cleanliness']))
        self.assertEqual(outputs['integrity'].shape, (self.batch_size, self.num_classes['integrity']))
    
    def test_model_factory_baseline(self):
        """Test baseline model creation."""
        model, loss_fn = ModelFactory.create_model_and_loss(
            model_type='baseline',
            num_classes=self.num_classes,
            device=self.device
        )
        
        self.assertIsInstance(model, torch.nn.Module)
        self.assertIsNotNone(loss_fn)
    
    def test_model_factory_improved(self):
        """Test improved model creation."""
        model, loss_fn = ModelFactory.create_model_and_loss(
            model_type='improved',
            num_classes=self.num_classes,
            device=self.device
        )
        
        self.assertIsInstance(model, torch.nn.Module)
        self.assertIsNotNone(loss_fn)
    
    def test_model_forward_pass(self):
        """Test that model can perform forward pass."""
        model, _ = ModelFactory.create_model_and_loss(
            model_type='baseline',
            num_classes=self.num_classes,
            device=self.device
        )
        
        # Create dummy batch
        batch_size = 2
        x = torch.randn(batch_size, 3, 224, 224)
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            outputs = model(x)
        
        self.assertIn('cleanliness', outputs)
        self.assertIn('integrity', outputs)
        self.assertEqual(outputs['cleanliness'].shape[0], batch_size)
        self.assertEqual(outputs['integrity'].shape[0], batch_size)


class TestSmokeDataPrep(unittest.TestCase):
    """Test data preparation components."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary test image
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_path = os.path.join(self.temp_dir, 'test_image.jpg')
        
        # Create a simple test image
        test_image = Image.new('RGB', (224, 224), color='red')
        test_image.save(self.test_image_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_privacy_protector_creation(self):
        """Test privacy protector creation."""
        protector = PrivacyProtector()
        self.assertIsInstance(protector, PrivacyProtector)
    
    def test_privacy_protector_process_image(self):
        """Test privacy protector image processing."""
        protector = PrivacyProtector()
        
        # Load test image
        image = Image.open(self.test_image_path)
        
        # Process image (should not crash)
        processed_image = protector.process_image(image)
        self.assertIsInstance(processed_image, Image.Image)
    
    def test_data_preprocessor_creation(self):
        """Test data preprocessor creation."""
        preprocessor = DataPreprocessor()
        self.assertIsInstance(preprocessor, DataPreprocessor)
    
    def test_car_dataset_creation(self):
        """Test car dataset creation with minimal data."""
        # Create minimal dataset structure
        images = [self.test_image_path]
        labels = {
            'cleanliness': [0],  # clean
            'integrity': [0]     # intact
        }
        
        dataset = CarDataset(
            images=images,
            labels=labels,
            transform=None
        )
        
        self.assertEqual(len(dataset), 1)
        
        # Test getting item
        item = dataset[0]
        self.assertIn('image', item)
        self.assertIn('cleanliness', item)
        self.assertIn('integrity', item)


class TestSmokeTraining(unittest.TestCase):
    """Test training components."""
    
    def test_metrics_tracker_creation(self):
        """Test metrics tracker creation."""
        tracker = MetricsTracker()
        self.assertIsInstance(tracker, MetricsTracker)
    
    def test_early_stopping_creation(self):
        """Test early stopping creation."""
        early_stopping = EarlyStopping(patience=5, min_delta=0.001)
        self.assertIsInstance(early_stopping, EarlyStopping)
    
    def test_early_stopping_logic(self):
        """Test early stopping logic."""
        early_stopping = EarlyStopping(patience=2, min_delta=0.001)
        
        # Should not stop initially
        self.assertFalse(early_stopping.should_stop(1.0))
        
        # Should not stop with improvement
        self.assertFalse(early_stopping.should_stop(0.8))
        
        # Should not stop with small improvement within patience
        self.assertFalse(early_stopping.should_stop(0.81))
        
        # Should stop after patience exceeded
        self.assertFalse(early_stopping.should_stop(0.82))
        self.assertTrue(early_stopping.should_stop(0.83))
    
    @patch('torch.cuda.is_available', return_value=False)
    def test_trainer_creation(self, mock_cuda):
        """Test trainer creation."""
        # Create minimal components
        model, loss_fn = ModelFactory.create_model_and_loss(
            model_type='baseline',
            num_classes={
                'cleanliness': len(config.CLASS_LABELS['cleanliness']),
                'integrity': len(config.CLASS_LABELS['integrity'])
            },
            device=torch.device('cpu')
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        trainer = Trainer(
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=torch.device('cpu'),
            use_mixed_precision=False
        )
        
        self.assertIsInstance(trainer, Trainer)


class TestSmokeEvaluation(unittest.TestCase):
    """Test evaluation components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cpu')
        self.num_classes = {
            'cleanliness': len(config.CLASS_LABELS['cleanliness']),
            'integrity': len(config.CLASS_LABELS['integrity'])
        }
    
    @patch('os.path.exists', return_value=True)
    @patch('torch.load')
    def test_model_evaluator_creation(self, mock_load, mock_exists):
        """Test model evaluator creation."""
        # Mock model loading
        mock_model = MagicMock()
        mock_load.return_value = {
            'model_state_dict': {},
            'model_config': {'model_type': 'baseline'}
        }
        
        with patch('src.model.ModelFactory.create_model_and_loss') as mock_factory:
            mock_factory.return_value = (mock_model, None)
            
            evaluator = ModelEvaluator(
                model_path='dummy_path.pt',
                device=self.device
            )
            
            self.assertIsInstance(evaluator, ModelEvaluator)


class TestSmokeInference(unittest.TestCase):
    """Test inference components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_path = os.path.join(self.temp_dir, 'test_image.jpg')
        
        # Create a simple test image
        test_image = Image.new('RGB', (224, 224), color='blue')
        test_image.save(self.test_image_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('os.path.exists', return_value=True)
    @patch('torch.load')
    def test_car_state_predictor_creation(self, mock_load, mock_exists):
        """Test car state predictor creation."""
        # Mock model loading
        mock_model = MagicMock()
        mock_load.return_value = {
            'model_state_dict': {},
            'model_config': {'model_type': 'baseline'}
        }
        
        with patch('src.model.ModelFactory.create_model_and_loss') as mock_factory:
            mock_factory.return_value = (mock_model, None)
            
            predictor = CarStatePredictor(
                model_path='dummy_path.pt',
                model_type='baseline'
            )
            
            self.assertIsInstance(predictor, CarStatePredictor)


class TestSmokeIntegration(unittest.TestCase):
    """Integration smoke tests."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_path = os.path.join(self.temp_dir, 'test_image.jpg')
        
        # Create a simple test image
        test_image = Image.new('RGB', (224, 224), color='green')
        test_image.save(self.test_image_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_end_to_end_data_flow(self):
        """Test end-to-end data flow without actual model."""
        # Test data preprocessing
        preprocessor = DataPreprocessor()
        self.assertIsInstance(preprocessor, DataPreprocessor)
        
        # Test privacy protection
        protector = PrivacyProtector()
        image = Image.open(self.test_image_path)
        processed_image = protector.process_image(image)
        self.assertIsInstance(processed_image, Image.Image)
        
        # Test dataset creation
        images = [self.test_image_path]
        labels = {
            'cleanliness': [0],
            'integrity': [0]
        }
        
        dataset = CarDataset(
            images=images,
            labels=labels,
            transform=None
        )
        
        self.assertEqual(len(dataset), 1)
    
    def test_model_creation_and_forward_pass(self):
        """Test model creation and forward pass."""
        device = torch.device('cpu')
        num_classes = {
            'cleanliness': len(config.CLASS_LABELS['cleanliness']),
            'integrity': len(config.CLASS_LABELS['integrity'])
        }
        
        # Create model
        model, loss_fn = ModelFactory.create_model_and_loss(
            model_type='baseline',
            num_classes=num_classes,
            device=device
        )
        
        # Test forward pass
        batch_size = 1
        x = torch.randn(batch_size, 3, 224, 224)
        
        model.eval()
        with torch.no_grad():
            outputs = model(x)
        
        # Verify outputs
        self.assertIn('cleanliness', outputs)
        self.assertIn('integrity', outputs)
        
        # Test loss computation
        targets = {
            'cleanliness': torch.tensor([0]),
            'integrity': torch.tensor([0])
        }
        
        loss = loss_fn(outputs, targets)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertTrue(loss.item() >= 0)


class TestSmokeFileStructure(unittest.TestCase):
    """Test file structure and imports."""
    
    def test_project_structure(self):
        """Test that required project files exist."""
        project_root = Path(__file__).parent.parent
        
        # Required files
        required_files = [
            'README.md',
            'requirements.txt',
            'src/config.py',
            'src/data_prep.py',
            'src/model.py',
            'src/train.py',
            'src/evaluate.py',
            'src/infer.py',
            'app/demo.py',
            'presentation/outline.md',
            'LICENSE_DATA.md',
            'tests/test_smoke.py'
        ]
        
        for file_path in required_files:
            full_path = project_root / file_path
            self.assertTrue(full_path.exists(), f"Required file missing: {file_path}")
    
    def test_directory_structure(self):
        """Test that required directories exist."""
        project_root = Path(__file__).parent.parent
        
        # Required directories
        required_dirs = [
            'src',
            'app',
            'tests',
            'presentation'
        ]
        
        for dir_path in required_dirs:
            full_path = project_root / dir_path
            self.assertTrue(full_path.exists(), f"Required directory missing: {dir_path}")
            self.assertTrue(full_path.is_dir(), f"Path is not a directory: {dir_path}")


if __name__ == '__main__':
    # Configure test runner
    unittest.main(
        verbosity=2,
        buffer=True,
        catchbreak=True,
        failfast=False
    )