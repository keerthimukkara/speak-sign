"""
Sign Generator Module - Generate keypoints from fullset.h5 model
Uses gradient-based input optimization to find keypoints that the model recognizes.

This creates bidirectional consistency:
- Sign-to-Speech: fullset.h5 recognizes gestures
- Speech-to-Sign: Animations use keypoints optimized against the same model
"""

import os
import json
import h5py
import numpy as np
from typing import List, Dict, Optional

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf


class SignGenerator:
    """
    Generates sign keypoints by optimizing inputs against the gesture recognition model.
    """
    
    def __init__(self, model_path: str = None):
        # Determine model path
        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, 'fullset.h5')
        
        self.model_path = model_path
        self.model = None
        
        # Class labels (must match training - 90 classes)
        # Note: 'I' appears twice in original model
        self.class_labels = [
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            'A', 'Alright', 'Animal', 'B', 'Beautiful', 'Bed', 'Bedroom', 'Bird', 'Black', 'Blind',
            'C', 'Cat', 'Chair', 'Colour', 'Cow', 'D', 'Daughter', 'Deaf', 'Dog', 'Door', 'Dream',
            'E', 'F', 'Father', 'Fish', 'Friday', 'G', 'Good Morning', 'Good night', 'Grey',
            'H', 'Happy', 'He', 'Hello', 'Horse', 'How are you', 'I', 'I', 'It',
            'J', 'K', 'L', 'Loud', 'M', 'Monday', 'Mother', 'Mouse',
            'N', 'O', 'Orange', 'P', 'Parent', 'Pink', 'Pleased',
            'Q', 'Quiet', 'R', 'S', 'Sad', 'Saturday', 'She', 'Son', 'Sunday',
            'T', 'Table', 'Thank you', 'Thursday', 'Today', 'Tuesday',
            'U', 'Ugly', 'V', 'W', 'Wednesday', 'White', 'Window',
            'X', 'Y', 'You', 'Z'
        ]
        
        # Output directory
        self.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 
            'generated_signs'
        )
        
        # Generation parameters
        self.iterations = 1000
        self.learning_rate = 0.01
        self.confidence_threshold = 0.95  # Increased for higher precision
    
    def _anatomical_constraint(self, keypoints):
        """
        Compute anatomical constraint penalty for realistic hand poses.
        Penalizes extreme positions and unrealistic configurations.
        """
        # Penalize keypoints far from center (extreme positions)
        extreme_penalty = tf.reduce_mean(tf.maximum(tf.abs(keypoints - 0.5) - 0.3, 0))
        
        # Penalize large depth variations (z-coordinate extremes)
        z_coords = keypoints[:, :, 2::3]  # Every 3rd element starting from 2
        z_penalty = tf.reduce_mean(tf.maximum(tf.abs(z_coords - 0.5) - 0.2, 0))
        
        # Penalize unrealistic finger configurations (simplified)
        # Assume hand landmarks: wrist, thumb, index, middle, ring, pinky
        # Penalize if finger tips are behind palm in z-direction
        # This is a basic approximation
        palm_z = keypoints[:, :, 2]  # Wrist z
        finger_tip_indices = [8, 12, 16, 20]  # Tip landmarks (approximate)
        finger_tips_z = tf.gather(keypoints, finger_tip_indices, axis=2)  # Shape: (batch, time, 4)
        # Expand palm_z to match shape
        palm_z_expanded = tf.expand_dims(palm_z, axis=-1)  # Shape: (batch, time, 1)
        finger_penalty = tf.reduce_mean(tf.maximum(palm_z_expanded - finger_tips_z, 0))
        
        return extreme_penalty + z_penalty + finger_penalty
    
    def _load_model(self):
        """Load the model if not already loaded - rebuild architecture for compatibility"""
        if self.model is None:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model not found at {self.model_path}. "
                    f"Download fullset.h5 from Google Drive (see README.md)"
                )
            print(f"Loading model from {self.model_path}...")
            
            # Rebuild the model architecture (from training notebook)
            # and load weights only - this avoids Keras version compatibility issues
            num_classes = len(self.class_labels)
            
            # Use Input layer explicitly
            inputs = tf.keras.Input(shape=(30, 127))
            x = tf.keras.layers.Masking(mask_value=0.0)(inputs)
            x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True))(x)
            x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True))(x)
            x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(x)
            x = tf.keras.layers.Dense(256, activation='relu')(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Dropout(0.3)(x)
            x = tf.keras.layers.Dense(128, activation='relu')(x)
            x = tf.keras.layers.Dropout(0.2)(x)
            outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
            
            self.model = tf.keras.Model(inputs=inputs, outputs=outputs)
            
            # Load weights from h5 file
            try:
                self.model.load_weights(self.model_path)
                print("Model weights loaded successfully!")
            except Exception as e:
                print(f"Direct weight loading failed: {e}")
                print("Trying by_name loading...")
                try:
                    self.model.load_weights(self.model_path, by_name=True, skip_mismatch=True)
                    print("Model loaded with by_name method!")
                except Exception as e2:
                    print(f"by_name loading also failed: {e2}")
                    raise RuntimeError(f"Could not load model weights: {e}, {e2}")
    
    def generate_sign(self, target_sign: str, verbose: bool = True) -> np.ndarray:
        """
        Generate keypoints for a target sign using gradient optimization.
        
        Returns:
            numpy array of shape (30, 127)
        """
        self._load_model()
        
        if target_sign not in self.class_labels:
            raise ValueError(f"Unknown sign: {target_sign}")
        
        target_idx = self.class_labels.index(target_sign)
        
        # Initialize with centered random values + time index
        keypoints = np.random.uniform(0.3, 0.7, (1, 30, 127)).astype(np.float32)
        keypoints[:, :, -1] = np.linspace(0, 1, 30)  # Time index
        keypoints = tf.Variable(keypoints)
        
        optimizer = tf.optimizers.Adam(self.learning_rate)
        
        best_keypoints = None
        best_confidence = 0.0
        
        for i in range(self.iterations):
            with tf.GradientTape() as tape:
                prediction = self.model(keypoints, training=False)
                target_prob = prediction[0, target_idx]
                
                # Maximize target class + smoothness + anatomical constraints
                smooth_loss = tf.reduce_mean(tf.square(keypoints[:, 1:, :] - keypoints[:, :-1, :]))
                anatomical_loss = self._anatomical_constraint(keypoints)
                loss = -tf.math.log(target_prob + 1e-7) + 0.001 * smooth_loss + 0.01 * anatomical_loss
            
            gradients = tape.gradient(loss, keypoints)
            optimizer.apply_gradients([(gradients, keypoints)])
            keypoints.assign(tf.clip_by_value(keypoints, 0.0, 1.0))
            
            conf = float(target_prob)
            if conf > best_confidence:
                best_confidence = conf
                best_keypoints = keypoints.numpy().copy()
            
            if verbose and (i + 1) % 200 == 0:
                print(f"  Iter {i+1}: confidence={conf:.4f}")
            
            if conf > self.confidence_threshold:
                if verbose:
                    print(f"  Early stop at {i+1} with {conf:.4f}")
                break
        
        if verbose:
            print(f"  Final: {best_confidence:.4f}")
        
        return best_keypoints[0]  # Shape: (30, 127)
    
    def _is_valid_generated_file(self, path: str, sign: str) -> bool:
        """Check whether an existing generated sign file is valid and correctly recognized."""
        try:
            data = np.load(path)
            if data.shape != (30, 127) or not np.isfinite(data).all():
                return False
            
            # Quick verification: check if model recognizes it
            self._load_model()
            prediction = self.model.predict(np.expand_dims(data, 0), verbose=0)[0]
            target_idx = self.class_labels.index(sign)
            confidence = float(prediction[target_idx])
            return confidence >= self.confidence_threshold
        except Exception:
            return False
    
    def generate_all_signs(self, overwrite: bool = False) -> Dict[str, str]:
        """Generate and save keypoints for ALL signs"""
        os.makedirs(self.output_dir, exist_ok=True)
        
        results = {}
        total = len(self.class_labels)
        
        print(f"Generating {total} signs to {self.output_dir}")
        print("-" * 50)
        
        for idx, sign in enumerate(self.class_labels):
            safe_name = sign.replace(' ', '_')
            output_path = os.path.join(self.output_dir, f"{safe_name}.npy")
            
            if os.path.exists(output_path) and not overwrite:
                if self._is_valid_generated_file(output_path, sign):
                    print(f"[{idx+1}/{total}] {sign}: valid existing, skip")
                    results[sign] = output_path
                    continue
                print(f"[{idx+1}/{total}] {sign}: invalid existing file, regenerating")
            
            print(f"[{idx+1}/{total}] {sign}")
            try:
                keypoints = self.generate_sign(sign)
                np.save(output_path, keypoints)
                results[sign] = output_path
            except Exception as e:
                print(f"  ERROR: {e}")
                results[sign] = None
        
        successful = sum(1 for v in results.values() if v)
        print(f"\nDone: {successful}/{total} generated")
        return results
    
    def generate_single(self, sign: str) -> Optional[str]:
        """Generate and save a single sign"""
        os.makedirs(self.output_dir, exist_ok=True)
        
        safe_name = sign.replace(' ', '_')
        output_path = os.path.join(self.output_dir, f"{safe_name}.npy")
        
        try:
            keypoints = self.generate_sign(sign)
            np.save(output_path, keypoints)
            return output_path
        except Exception as e:
            print(f"ERROR: {e}")
            return None
    
    def load_sign(self, sign: str) -> Optional[np.ndarray]:
        """Load a previously generated sign"""
        safe_name = sign.replace(' ', '_')
        path = os.path.join(self.output_dir, f"{safe_name}.npy")
        
        if os.path.exists(path):
            return np.load(path)
        return None
    
    def list_generated(self) -> List[str]:
        """List all generated signs"""
        if not os.path.exists(self.output_dir):
            return []
        
        return [f[:-4].replace('_', ' ') for f in os.listdir(self.output_dir) if f.endswith('.npy')]
    
    def verify_sign(self, sign: str) -> Dict:
        """Verify a generated sign is correctly recognized and compute quality metrics"""
        self._load_model()
        
        keypoints = self.load_sign(sign)
        if keypoints is None:
            return {'success': False, 'error': 'Not generated'}
        
        prediction = self.model.predict(np.expand_dims(keypoints, 0), verbose=0)[0]
        predicted_idx = np.argmax(prediction)
        
        # Compute anatomical constraint violation (lower is better)
        anatomical_score = float(tf.reduce_mean(self._anatomical_constraint(tf.convert_to_tensor(keypoints, dtype=tf.float32))).numpy())
        
        # Compute motion smoothness (lower variance in position changes is better)
        position_changes = np.abs(keypoints[1:, :126] - keypoints[:-1, :126])
        smoothness_score = float(np.mean(position_changes))
        
        # Naturalness score (higher is better: low anatomical violation + smooth motion)
        naturalness = 1.0 / (1.0 + anatomical_score + smoothness_score)
        
        return {
            'target': sign,
            'predicted': self.class_labels[predicted_idx],
            'confidence': float(prediction[predicted_idx]),
            'correct': self.class_labels[predicted_idx] == sign,
            'anatomical_score': anatomical_score,
            'smoothness_score': smoothness_score,
            'naturalness': naturalness
        }


# CLI usage
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true', help='Generate all signs')
    parser.add_argument('--resume', action='store_true', help='Resume generation by skipping already generated signs')
    parser.add_argument('--sign', type=str, help='Generate specific sign')
    parser.add_argument('--list', action='store_true', help='List generated')
    parser.add_argument('--verify', type=str, help='Verify a sign')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing generated sign files')
    
    args = parser.parse_args()
    gen = SignGenerator()
    
    if args.all:
        gen.generate_all_signs(args.overwrite)
    elif args.resume:
        gen.generate_all_signs(overwrite=False)
    elif args.sign:
        gen.generate_single(args.sign)
    elif args.list:
        for s in gen.list_generated():
            print(s)
    elif args.verify:
        print(gen.verify_sign(args.verify))
    else:
        parser.print_help()
