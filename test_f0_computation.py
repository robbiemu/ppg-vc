#!/usr/bin/env python3
"""
Test script to validate torchaudio-based F0 computation.
This script creates synthetic audio and tests F0 extraction.
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add the project root to Python path
sys.path.insert(0, '/Users/Shared/Public/github/ppg-vc')

from src.audio_processing import AudioProcessor
from utils.f0_utils import compute_f0

def create_synthetic_audio(frequency=220.0, duration=1.0, sample_rate=16000):
    """Create a synthetic audio signal with known fundamental frequency."""
    t = np.linspace(0, duration, int(sample_rate * duration))
    # Create a harmonic signal with fundamental frequency
    signal = np.sin(2 * np.pi * frequency * t)  # Fundamental
    signal += 0.5 * np.sin(2 * np.pi * 2 * frequency * t)  # 2nd harmonic
    signal += 0.3 * np.sin(2 * np.pi * 3 * frequency * t)  # 3rd harmonic
    
    # Add some noise
    noise = 0.1 * np.random.normal(0, 1, len(signal))
    signal = signal + noise
    
    return signal.astype(np.float32)

def main():
    """Main function to test F0 computation."""
    print("=" * 60)
    print("Testing torchaudio-based F0 computation")
    print("=" * 60)
    print("Speech F0 ranges:")
    print("  Male speech: ~85-180 Hz")
    print("  Female speech: ~165-265 Hz")
    print("  Children: ~250-400 Hz")
    print()
    
    # Create synthetic audio signals with different fundamental frequencies
    test_frequencies = [110.0, 220.0, 330.0, 400.0, 440.0]  # A2, A3, ~E4, upper speech range, A4
    sample_rate = 16000
    duration = 1.0
    
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {duration} seconds")
    print()
    
    results = []
    
    for target_freq in test_frequencies:
        print(f"Testing F0 extraction for {target_freq} Hz...")
        
        # Create synthetic signal
        audio = create_synthetic_audio(target_freq, duration, sample_rate)
        
        # Compute F0 using our torchaudio implementation
        try:
            f0 = compute_f0(audio, sr=sample_rate, frame_period=10.0)
            
            # Analyze results
            voiced_frames = f0[f0 > 0]
            if len(voiced_frames) > 0:
                mean_f0 = np.mean(voiced_frames)
                std_f0 = np.std(voiced_frames)
                
                print(f"  Target F0: {target_freq:.1f} Hz")
                print(f"  Detected F0: {mean_f0:.1f} ± {std_f0:.1f} Hz")
                print(f"  Error: {abs(mean_f0 - target_freq):.1f} Hz ({abs(mean_f0 - target_freq)/target_freq*100:.1f}%)")
                print(f"  Voiced frames: {len(voiced_frames)}/{len(f0)} ({len(voiced_frames)/len(f0)*100:.1f}%)")
                
                results.append({
                    'target': target_freq,
                    'detected': mean_f0,
                    'error': abs(mean_f0 - target_freq),
                    'voiced_ratio': len(voiced_frames) / len(f0)
                })
            else:
                print(f"  No voiced frames detected!")
                results.append({
                    'target': target_freq,
                    'detected': 0,
                    'error': target_freq,
                    'voiced_ratio': 0
                })
        
        except Exception as e:
            print(f"  Error computing F0: {e}")
            results.append({
                'target': target_freq,
                'detected': 0,
                'error': target_freq,
                'voiced_ratio': 0
            })
        
        print()
    
    # Summary
    print("=" * 60)
    print("Summary:")
    print("=" * 60)
    
    successful_extractions = [r for r in results if r['voiced_ratio'] > 0.5]
    
    # Separate analysis for speech-range frequencies
    speech_range_results = [r for r in results if r['target'] <= 265]  # Up to female speech range
    high_freq_results = [r for r in results if r['target'] > 265]  # Above typical speech
    
    if speech_range_results:
        speech_avg_error = np.mean([r['error'] for r in speech_range_results])
        speech_avg_voiced = np.mean([r['voiced_ratio'] for r in speech_range_results])
        
        print(f"Speech-range performance (≤265 Hz):")
        print(f"  Tests: {len(speech_range_results)}")
        print(f"  Average error: {speech_avg_error:.1f} Hz")
        print(f"  Average voiced ratio: {speech_avg_voiced*100:.1f}%")
        
        if speech_avg_error < 10:
            print("  ✅ Excellent performance for speech frequencies!")
        elif speech_avg_error < 20:
            print("  ✅ Good performance for speech frequencies!")
        else:
            print("  ⚠️  Moderate performance for speech frequencies.")
    
    if high_freq_results:
        high_avg_error = np.mean([r['error'] for r in high_freq_results])
        high_avg_voiced = np.mean([r['voiced_ratio'] for r in high_freq_results])
        
        print(f"\nHigh-frequency performance (>265 Hz):")
        print(f"  Tests: {len(high_freq_results)}")
        print(f"  Average error: {high_avg_error:.1f} Hz")
        print(f"  Average voiced ratio: {high_avg_voiced*100:.1f}%")
        print(f"  ⚠️  Expected: Pitch detection algorithms typically struggle with frequencies >400Hz")
    
    if successful_extractions:
        avg_error = np.mean([r['error'] for r in successful_extractions])
        avg_voiced_ratio = np.mean([r['voiced_ratio'] for r in successful_extractions])
        
        print(f"\nOverall performance:")
        print(f"  Successful extractions: {len(successful_extractions)}/{len(results)}")
        print(f"  Overall average error: {avg_error:.1f} Hz")
        
        # More nuanced assessment
        if len(speech_range_results) > 0 and np.mean([r['error'] for r in speech_range_results]) < 10:
            print("  ✅ F0 extraction is working well for speech applications!")
        elif avg_error < 20:
            print("  ✅ F0 extraction appears to be working correctly!")
        else:
            print("  ⚠️  F0 extraction has high error rates.")
    else:
        print("❌ F0 extraction failed for all test cases.")
    
    print("=" * 60)
    print("torchaudio F0 computation test completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
