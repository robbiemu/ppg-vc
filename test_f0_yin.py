#!/usr/bin/env python3
"""
Test script for YIN F0 extraction as specified in docs/tasks/yin.task.md
Tests YIN algorithm performance against synthetic sine waves.
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import time

# Add the project root to Python path
sys.path.insert(0, '/Users/Shared/Public/github/ppg-vc')

from utils.f0_utils import compute_f0

def generate_sine(freq: float, sr: int, duration: float = 1.0):
    """Generate synthetic sine wave at specified frequency."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.1 * np.sin(2 * np.pi * freq * t).astype(np.float32)

def test_sine_frequencies():
    """Test YIN F0 extraction on synthetic sine waves."""
    sr = 16000
    test_freqs = [110, 220, 330, 400, 440]
    
    print("=" * 60)
    print("YIN F0 Extraction Test - Synthetic Sine Waves")
    print("=" * 60)
    
    results_yin = []
    results_torchaudio = []
    
    for f in test_freqs:
        wav = generate_sine(f, sr)
        
        # Test YIN backend
        try:
            f0_yin = compute_f0(wav, sr, backend="yin")
            voiced_frames_yin = f0_yin[f0_yin > 0]
            
            if len(voiced_frames_yin) > 0:
                mean_f0_yin = np.mean(voiced_frames_yin)
                error_yin = abs(mean_f0_yin - f)
                results_yin.append({
                    'target': f,
                    'detected': mean_f0_yin,
                    'error': error_yin,
                    'error_pct': error_yin / f * 100
                })
                print(f"YIN:        {f} Hz → {mean_f0_yin:.1f} Hz (error {error_yin:.1f} Hz, {error_yin/f*100:.1f}%)")
            else:
                print(f"YIN:        {f} Hz → No voiced frames detected!")
                results_yin.append({
                    'target': f, 'detected': 0, 'error': f, 'error_pct': 100
                })
        except Exception as e:
            print(f"YIN:        {f} Hz → Error: {e}")
            results_yin.append({
                'target': f, 'detected': 0, 'error': f, 'error_pct': 100
            })
        
        # Test torchaudio backend for comparison
        try:
            f0_ta = compute_f0(wav, sr, backend="torchaudio") 
            voiced_frames_ta = f0_ta[f0_ta > 0]
            
            if len(voiced_frames_ta) > 0:
                mean_f0_ta = np.mean(voiced_frames_ta)
                error_ta = abs(mean_f0_ta - f)
                results_torchaudio.append({
                    'target': f,
                    'detected': mean_f0_ta,
                    'error': error_ta,
                    'error_pct': error_ta / f * 100
                })
                print(f"TorchAudio: {f} Hz → {mean_f0_ta:.1f} Hz (error {error_ta:.1f} Hz, {error_ta/f*100:.1f}%)")
            else:
                print(f"TorchAudio: {f} Hz → No voiced frames detected!")
                results_torchaudio.append({
                    'target': f, 'detected': 0, 'error': f, 'error_pct': 100
                })
        except Exception as e:
            print(f"TorchAudio: {f} Hz → Error: {e}")
            results_torchaudio.append({
                'target': f, 'detected': 0, 'error': f, 'error_pct': 100
            })
        
        print()
    
    return results_yin, results_torchaudio

def benchmark_runtime():
    """Benchmark YIN vs TorchAudio runtime."""
    print("=" * 60)
    print("Runtime Benchmark")
    print("=" * 60)
    
    # Generate 5-second test signal
    wav = generate_sine(220, 16000, 5.0)
    
    # Benchmark YIN
    try:
        start = time.time()
        _ = compute_f0(wav, 16000, backend="yin")
        yin_time = time.time() - start
        print(f"YIN runtime:        {yin_time:.4f} seconds")
    except Exception as e:
        print(f"YIN runtime:        Error - {e}")
        yin_time = float('inf')
    
    # Benchmark TorchAudio
    try:
        start = time.time()
        _ = compute_f0(wav, 16000, backend="torchaudio")
        ta_time = time.time() - start
        print(f"TorchAudio runtime: {ta_time:.4f} seconds")
        
        if yin_time != float('inf'):
            speedup = ta_time / yin_time
            print(f"Speed ratio (TA/YIN): {speedup:.2f}x")
        
    except Exception as e:
        print(f"TorchAudio runtime: Error - {e}")

def analyze_results(results_yin, results_torchaudio):
    """Analyze and compare YIN vs TorchAudio results."""
    print("=" * 60)
    print("Analysis")
    print("=" * 60)
    
    # Speech range analysis (up to 265 Hz)
    speech_yin = [r for r in results_yin if r['target'] <= 265]
    speech_ta = [r for r in results_torchaudio if r['target'] <= 265]
    
    if speech_yin:
        avg_error_yin_speech = np.mean([r['error'] for r in speech_yin])
        print(f"YIN Speech Range (≤265 Hz):")
        print(f"  Average error: {avg_error_yin_speech:.1f} Hz")
        
        if avg_error_yin_speech < 1:
            print(f"  ✅ Excellent speech-range performance!")
        elif avg_error_yin_speech < 10:
            print(f"  ✅ Good speech-range performance!")
        else:
            print(f"  ⚠️  Moderate speech-range performance.")
    
    if speech_ta:
        avg_error_ta_speech = np.mean([r['error'] for r in speech_ta])
        print(f"TorchAudio Speech Range (≤265 Hz):")
        print(f"  Average error: {avg_error_ta_speech:.1f} Hz")
    
    # High frequency analysis (>265 Hz)
    high_yin = [r for r in results_yin if r['target'] > 265]
    high_ta = [r for r in results_torchaudio if r['target'] > 265]
    
    if high_yin:
        avg_error_yin_high = np.mean([r['error'] for r in high_yin])
        print(f"\\nYIN High Frequency (>265 Hz):")
        print(f"  Average error: {avg_error_yin_high:.1f} Hz")
        
        # Check for systematic halving (sub-harmonic detection)
        halving_count = sum(1 for r in high_yin if abs(r['detected'] - r['target']/2) < abs(r['detected'] - r['target']))
        print(f"  Sub-harmonic detections: {halving_count}/{len(high_yin)}")
        
        if avg_error_yin_high < 20:
            print(f"  ✅ Excellent high-frequency performance!")
        elif avg_error_yin_high < 50:
            print(f"  ✅ Good high-frequency performance!")
        else:
            print(f"  ⚠️  High-frequency challenges detected.")
    
    if high_ta:
        avg_error_ta_high = np.mean([r['error'] for r in high_ta])
        print(f"TorchAudio High Frequency (>265 Hz):")
        print(f"  Average error: {avg_error_ta_high:.1f} Hz")
        
        # Check for systematic halving
        halving_count_ta = sum(1 for r in high_ta if abs(r['detected'] - r['target']/2) < abs(r['detected'] - r['target']))
        print(f"  Sub-harmonic detections: {halving_count_ta}/{len(high_ta)}")

def main():
    """Main test function."""
    print("Testing YIN F0 Extraction Implementation")
    print("Based on: docs/tasks/yin.task.md")
    
    # Test sine frequencies
    results_yin, results_torchaudio = test_sine_frequencies()
    
    # Analyze results
    analyze_results(results_yin, results_torchaudio)
    
    # Benchmark runtime
    benchmark_runtime()
    
    print("=" * 60)
    print("YIN F0 extraction test completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
