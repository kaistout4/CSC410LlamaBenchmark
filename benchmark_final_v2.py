import subprocess
import time
import json
import argparse
import platform
import psutil
import os
from datetime import datetime
import threading

# Global variables for model caching
_model = None
_tokenizer = None
_first_token_time = None

def run_ollama(prompt, max_tokens):
    """Run inference using Ollama (Mac)"""
    global _first_token_time
    
    mem_before = get_memory_usage()
    
    start = time.time()
    
    # Stream output to capture TTFT
    process = subprocess.Popen(
        ["ollama", "run", "llama3.1:8b", prompt],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    output_lines = []
    first_token_received = False
    ttft = None
    
    for line in process.stdout:
        if not first_token_received:
            ttft = time.time() - start
            first_token_received = True
        output_lines.append(line)
    
    process.wait()
    latency = time.time() - start
    
    output = ''.join(output_lines)
    output_tokens = len(output.split()) * 1.3
    
    mem_after = get_memory_usage()
    mem_peak = max(mem_before, mem_after)
    
    return {
        "output": output,
        "latency": latency,
        "ttft": ttft if ttft else latency,  # fallback if streaming didn't work
        "output_tokens": int(output_tokens),
        "memory_peak_gb": round(mem_peak, 2),
        "gpu_metrics": None  # Mac Metal metrics harder to get
    }

def run_transformers(prompt, max_tokens, model_path="meta-llama/Meta-Llama-3.1-8B-Instruct"):
    """Run inference using Hugging Face Transformers (AWS/Azure)"""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
    
    # Load model and tokenizer (will be cached after first run)
    global _model, _tokenizer
    if _model is None:
        print("Loading model (first run only)...")
        load_start = time.time()
        _tokenizer = AutoTokenizer.from_pretrained(model_path)
        _model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        load_time = time.time() - load_start
        print(f"✓ Model loaded in {load_time:.2f}s")
    
    mem_before = get_memory_usage()
    gpu_before = get_gpu_metrics()
    
    # Tokenize input
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    input_tokens = inputs['input_ids'].shape[1]
    
    # Setup streaming to capture TTFT
    streamer = TextIteratorStreamer(_tokenizer, skip_special_tokens=True)
    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        streamer=streamer
    )
    
    ttft = None
    start = time.time()
    
    # Run generation in thread to allow streaming
    thread = threading.Thread(target=_model.generate, kwargs=generation_kwargs)
    thread.start()
    
    # Capture first token time
    first_chunk = True
    generated_text = ""
    for text in streamer:
        if first_chunk:
            ttft = time.time() - start
            first_chunk = False
        generated_text += text
    
    thread.join()
    latency = time.time() - start
    
    # Count tokens
    output_tokens = len(_tokenizer.encode(generated_text))
    
    mem_after = get_memory_usage()
    mem_peak = max(mem_before, mem_after)
    gpu_after = get_gpu_metrics()
    
    return {
        "output": generated_text,
        "latency": latency,
        "ttft": ttft if ttft else latency,
        "output_tokens": output_tokens,
        "memory_peak_gb": round(mem_peak, 2),
        "gpu_metrics": gpu_after
    }

def get_gpu_metrics():
    """Get GPU utilization and memory usage"""
    try:
        import torch
        if torch.cuda.is_available():
            # NVIDIA GPU metrics
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                 '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                values = result.stdout.strip().split(',')
                return {
                    'gpu_utilization_percent': float(values[0].strip()),
                    'gpu_memory_used_mb': float(values[1].strip()),
                    'gpu_memory_total_mb': float(values[2].strip()),
                    'gpu_temperature_c': float(values[3].strip())
                }
    except:
        pass
    return None

def get_memory_usage():
    """Get current RAM usage in GB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024**3

def get_system_info():
    """Gather system information"""
    return {
        "platform": platform.system(),
        "processor": platform.processor(),
        "cpu_count": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": platform.python_version()
    }
    """Gather system information"""
    return {
        "platform": platform.system(),
        "processor": platform.processor(),
        "cpu_count": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": platform.python_version()
    }

def run_benchmark(framework, model_path=None, cost_per_hour=0.0):
    """Run the benchmark suite"""
    
    print("="*70)
    print(f"LLM INFERENCE BENCHMARK - {framework.upper()}")
    print("="*70)
    
    # System info
    sys_info = get_system_info()
    print(f"\nSystem: {sys_info['platform']}")
    print(f"Processor: {sys_info['processor']}")
    print(f"RAM: {sys_info['ram_gb']} GB")
    
    if cost_per_hour > 0:
        print(f"Cost: ${cost_per_hour:.4f}/hour")
    
    # Add GPU info for cloud platforms
    if framework == "transformers":
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                print(f"GPU: {gpu_name}")
                print(f"GPU Memory: {gpu_memory:.2f} GB")
                sys_info['gpu'] = gpu_name
                sys_info['gpu_memory_gb'] = round(gpu_memory, 2)
        except:
            pass
    
    # Benchmark prompts with controlled output sizes
    test_cases = [
        {
            "name": "Short Response (100 tokens)",
            "prompt": "List 5 benefits of cloud computing. Be concise, use exactly 5 bullet points with 1 sentence each.",
            "max_tokens": 100
        },
        {
            "name": "Medium Response (250 tokens)",
            "prompt": "Explain how neural networks work. Include: 1) basic concept, 2) layers and neurons, 3) forward propagation, 4) backpropagation. Use about 250 words.",
            "max_tokens": 250
        },
        {
            "name": "Long Response (500 tokens)",
            "prompt": "Write a technical article about microservices architecture. Cover: benefits, challenges, best practices, and when to use it. Aim for approximately 500 words with detailed explanations.",
            "max_tokens": 500
        },
        {
            "name": "Very Long Response (1000 tokens)",
            "prompt": "Provide a comprehensive guide to designing a scalable web application. Include: architecture patterns, database choices, caching strategies, load balancing, security considerations, monitoring, and deployment strategies. Write a detailed technical guide of approximately 1000 words.",
            "max_tokens": 1000
        }
    ]
    
    results = []
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n[{i}/{len(test_cases)}] Running: {test['name']}")
        print(f"Expected output: ~{test['max_tokens']} tokens")
        print("-" * 70)
        
        try:
            if framework == "ollama":
                result = run_ollama(test['prompt'], test['max_tokens'])
            elif framework == "transformers":
                result = run_transformers(test['prompt'], test['max_tokens'], model_path)
            else:
                raise ValueError(f"Unknown framework: {framework}")
            
            throughput = result['output_tokens'] / result['latency'] if result['latency'] > 0 else 0
            
            # Calculate cost metrics
            cost_per_token = 0
            cost_per_request = 0
            if cost_per_hour > 0:
                cost_per_second = cost_per_hour / 3600
                cost_per_request = cost_per_second * result['latency']
                cost_per_token = cost_per_request / result['output_tokens'] if result['output_tokens'] > 0 else 0
            
            # Store results
            test_result = {
                "test_name": test['name'],
                "target_tokens": test['max_tokens'],
                "actual_tokens": result['output_tokens'],
                "latency_seconds": round(result['latency'], 2),
                "ttft_seconds": round(result['ttft'], 2),
                "throughput_tokens_per_sec": round(throughput, 2),
                "memory_peak_gb": result.get('memory_peak_gb'),
                "gpu_metrics": result.get('gpu_metrics'),
                "cost_per_request": round(cost_per_request, 6) if cost_per_hour > 0 else None,
                "cost_per_token": round(cost_per_token, 8) if cost_per_hour > 0 else None,
                "prompt": test['prompt'][:60] + "..."
            }
            results.append(test_result)
            
            # Print results
            print(f"✓ Latency: {test_result['latency_seconds']:.2f}s")
            print(f"✓ TTFT: {test_result['ttft_seconds']:.2f}s")
            print(f"✓ Tokens Generated: {test_result['actual_tokens']} (target: {test['max_tokens']})")
            print(f"✓ Throughput: {test_result['throughput_tokens_per_sec']:.2f} tok/s")
            if test_result['memory_peak_gb']:
                print(f"✓ Peak Memory: {test_result['memory_peak_gb']:.2f} GB")
            if result.get('gpu_metrics'):
                gpu = result['gpu_metrics']
                print(f"✓ GPU Utilization: {gpu['gpu_utilization_percent']:.1f}%")
                print(f"✓ GPU Memory: {gpu['gpu_memory_used_mb']:.0f}/{gpu['gpu_memory_total_mb']:.0f} MB")
                print(f"✓ GPU Temp: {gpu['gpu_temperature_c']:.1f}°C")
            if cost_per_hour > 0:
                print(f"✓ Cost/Request: ${test_result['cost_per_request']:.6f}")
                print(f"✓ Cost/Token: ${test_result['cost_per_token']:.8f}")
            
        except Exception as e:
            print(f"✗ Error: {str(e)}")
            results.append({
                "test_name": test['name'],
                "error": str(e)
            })
    
    # Calculate averages
    successful_results = [r for r in results if 'latency_seconds' in r]
    
    if successful_results:
        avg_latency = sum(r['latency_seconds'] for r in successful_results) / len(successful_results)
        avg_ttft = sum(r['ttft_seconds'] for r in successful_results) / len(successful_results)
        avg_throughput = sum(r['throughput_tokens_per_sec'] for r in successful_results) / len(successful_results)
        total_tokens = sum(r['actual_tokens'] for r in successful_results)
        total_time = sum(r['latency_seconds'] for r in successful_results)
        
        # Cost calculations
        total_cost = None
        cost_per_1m_tokens = None
        if cost_per_hour > 0:
            total_cost = sum(r['cost_per_request'] for r in successful_results if r['cost_per_request'])
            avg_cost_per_token = total_cost / total_tokens if total_tokens > 0 else 0
            cost_per_1m_tokens = avg_cost_per_token * 1_000_000
        
        # Print summary
        print("\n" + "="*70)
        print("BENCHMARK SUMMARY")
        print("="*70)
        print(f"{'Metric':<35} {'Value':<20}")
        print("-"*70)
        print(f"{'Framework':<35} {framework:<20}")
        print(f"{'Tests Completed':<35} {len(successful_results)}/{len(test_cases)}")
        print(f"{'Total Tokens Generated':<35} {total_tokens}")
        print(f"{'Total Time':<35} {total_time:.2f}s")
        print(f"{'Average Latency':<35} {avg_latency:.2f}s")
        print(f"{'Average TTFT':<35} {avg_ttft:.2f}s")
        print(f"{'Average Throughput':<35} {avg_throughput:.2f} tok/s")
        if cost_per_hour > 0:
            print(f"{'Total Cost':<35} ${total_cost:.6f}")
            print(f"{'Cost per 1M tokens':<35} ${cost_per_1m_tokens:.2f}")
        print("="*70)
        
        # Detailed table
        print("\nDETAILED RESULTS:")
        if cost_per_hour > 0:
            print(f"{'Test':<25} {'Tokens':<8} {'Latency':<10} {'TTFT':<8} {'Throughput':<12} {'Cost/Req'}")
            print("-"*70)
            for r in successful_results:
                print(f"{r['test_name']:<25} {r['actual_tokens']:<8} {r['latency_seconds']:<10}s {r['ttft_seconds']:<8}s {r['throughput_tokens_per_sec']:<12.2f} ${r['cost_per_request']:.6f}")
        else:
            print(f"{'Test':<30} {'Tokens':<10} {'Latency':<12} {'TTFT':<10} {'Throughput'}")
            print("-"*70)
            for r in successful_results:
                print(f"{r['test_name']:<30} {r['actual_tokens']:<10} {r['latency_seconds']:<12}s {r['ttft_seconds']:<10}s {r['throughput_tokens_per_sec']:.2f} tok/s")
        
        # Save to file
        output_file = f"benchmark_{framework}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_data = {
            "timestamp": datetime.now().isoformat(),
            "framework": framework,
            "cost_per_hour": cost_per_hour,
            "system_info": sys_info,
            "results": results,
            "summary": {
                "avg_latency": avg_latency,
                "avg_ttft": avg_ttft,
                "avg_throughput": avg_throughput,
                "total_tokens": total_tokens,
                "total_time": total_time,
                "total_cost": total_cost,
                "cost_per_1m_tokens": cost_per_1m_tokens
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\n✓ Results saved to: {output_file}")
        
        return output_data
    else:
        print("\n✗ No successful test runs")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Cross-platform LLM inference benchmark')
    parser.add_argument('--framework', type=str, required=True, 
                       choices=['ollama', 'transformers'],
                       help='Inference framework to use')
    parser.add_argument('--model-path', type=str, 
                       default='meta-llama/Meta-Llama-3.1-8B-Instruct',
                       help='Model path for transformers (HuggingFace model ID or local path)')
    parser.add_argument('--cost-per-hour', type=float, default=0.0,
                       help='Cloud instance cost per hour in USD (e.g., 0.526 for g4dn.xlarge)')
    
    args = parser.parse_args()
    
    print(f"\nStarting benchmark with {args.framework}...")
    
    if args.framework == 'ollama':
        # Check if Ollama is running
        try:
            subprocess.run(['ollama', 'list'], capture_output=True, check=True)
        except:
            print("ERROR: Ollama server not running. Start it with: ollama serve &")
            exit(1)
        run_benchmark(args.framework, cost_per_hour=args.cost_per_hour)
    elif args.framework == 'transformers':
        print(f"Using model: {args.model_path}")
        run_benchmark(args.framework, args.model_path, args.cost_per_hour)