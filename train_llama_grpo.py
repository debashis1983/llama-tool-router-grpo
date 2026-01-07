#!/usr/bin/env python3
"""
GRPO Training for Function Calling using xLAM Dataset

This script implements Group Relative Policy Optimization (GRPO) for training
LLMs on function calling using the Salesforce xLAM dataset.

Dataset: Salesforce/xlam-function-calling-60k (June 2024)
Format:
  - query: User question
  - tools: List of available functions
  - answers: List of function calls [{"name": "...", "arguments": {...}}]

Usage:
    
    # Step: GRPO refinement  
    python train_llama_grpo.py --train --epochs 3 \
  --model-name /home/jovyan/Agents/llama3.2-1b-Instruct \
  --ref-model-name /home/jovyan/llama3.2-3B-Instruct
"""

import os
import json
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset as hf_load_dataset
from tqdm import tqdm


# =============================================================================
# xLAM FORMAT HANDLER
# =============================================================================

class XLAMFormat:
    """Handle xLAM dataset format for function calling."""
    
    @staticmethod
    def format_prompt(query: str, tools: List[Dict]) -> str:
        """Format prompt with tools for LLaMA 3.2 3B"""
        
        # Format tools description
        tools_text = ""
        for i, tool in enumerate(tools, 1):
            tools_text += f"{i}. {tool['name']}\n"
            tools_text += f"   Description: {tool.get('description', 'N/A')}\n"
            
            # Extract parameter names from nested structure
            params = tool.get('parameters', {})
            if params:
                param_names = list(params.keys())
                tools_text += f"   Parameters: {', '.join(param_names)}\n"
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a function calling assistant. Based on the user's query, call the appropriate function with correct arguments.

Available functions:
{tools_text}
Respond with a JSON object in this format:
{{"name": "function_name", "arguments": {{"param1": "value1"}}}}

Only output the JSON, nothing else.<|eot_id|><|start_header_id|>user<|end_header_id|>

{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        return prompt
    
    @staticmethod
    def parse_response(response: str) -> Dict[str, Any]:
        """Parse model response to extract function call."""
        import re
        
        response = response.strip()
        
        # Remove markdown code blocks
        response = re.sub(r'```json\s*', '', response)
        response = re.sub(r'```\s*', '', response)
        
        # Remove any special tokens
        response = re.sub(r'<\|[^|]+\|>', '', response)
        
        # Find JSON object
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        
        if not json_match:
            return {"name": "", "arguments": {}}
        
        json_str = json_match.group()
        
        try:
            parsed = json.loads(json_str)
            
            # Standard format: {"name": "func", "arguments": {...}}
            if "name" in parsed:
                name = parsed.get("name", "")
                args = parsed.get("arguments", {})
                
                # Handle string arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except:
                        args = {}
                
                return {
                    "name": name,
                    "arguments": args if isinstance(args, dict) else {}
                }
            
            # Alternative format: {"function_name": result, ...}
            # This happens when model outputs wrong format
            # Try to extract function name from keys that look like function names
            for key in parsed.keys():
                # Check if key looks like a function name (snake_case or camelCase)
                if re.match(r'^[a-z][a-z0-9_]*$', key) or re.match(r'^[a-z][a-zA-Z0-9]*$', key):
                    # Check if value could be arguments (dict) or a simple value
                    value = parsed[key]
                    if isinstance(value, dict):
                        return {"name": key, "arguments": value}
                    elif isinstance(value, (bool, int, float, str)):
                        # Model output result instead of arguments - wrong format
                        # Return the function name but no valid arguments
                        return {"name": key, "arguments": {}}
            
            return {"name": "", "arguments": {}}
            
        except json.JSONDecodeError:
            # Try to fix common issues
            try:
                # Replace single quotes
                fixed = json_str.replace("'", '"')
                parsed = json.loads(fixed)
                return {
                    "name": parsed.get("name", ""),
                    "arguments": parsed.get("arguments", {})
                }
            except:
                return {"name": "", "arguments": {}}
    
    @staticmethod
    def format_expected_output(answer: Dict) -> str:
        """Format expected output for training."""
        return json.dumps({
            "name": answer.get("name", ""),
            "arguments": answer.get("arguments", {})
        })


# =============================================================================
# REWARD FUNCTION
# =============================================================================

class XLAMReward:
    """
    Strict reward function for xLAM function calling.
    
    Scoring:
    - 10%: Valid JSON format with "name" field
    - 50%: Correct function name (exact match)
    - 40%: Correct arguments (only if function is correct)
    """
    
    def __init__(self, debug: bool = False):
        self.debug = debug
        self.debug_count = 0
    
    def compute(
        self,
        response: str,
        ground_truth: Dict[str, Any],
    ) -> float:
        """Compute reward for a response."""
        
        # Parse response
        parsed = XLAMFormat.parse_response(response)
        
        # Debug output
        if self.debug and self.debug_count < 5:
            print(f"\n[DEBUG Reward #{self.debug_count}]")
            print(f"  Response: {response[:200]}")
            print(f"  Parsed: {parsed}")
            print(f"  Ground truth: {ground_truth}")
            self.debug_count += 1
        
        total_reward = 0.0
        
        # 1. Format reward (10%) - valid JSON with name
        if parsed.get("name"):
            total_reward += 0.1
        
        # 2. Function name reward (50%) - exact match
        gt_name = ground_truth.get("name", "")
        pred_name = parsed.get("name", "")
        
        if pred_name and gt_name:
            if pred_name.lower().strip() == gt_name.lower().strip():
                total_reward += 0.5
                
                # 3. Arguments reward (40%) - only if function correct
                gt_args = ground_truth.get("arguments", {})
                pred_args = parsed.get("arguments", {})
                
                arg_reward = self._compute_arg_reward(pred_args, gt_args)
                total_reward += 0.4 * arg_reward
        
        return min(max(total_reward, 0.0), 1.0)
    
    def _compute_arg_reward(
        self,
        predicted: Dict[str, Any],
        expected: Dict[str, Any],
    ) -> float:
        """Compute argument matching reward."""
        
        if not expected:
            return 1.0  # No args expected
        
        if not predicted:
            return 0.0  # Args expected but none provided
        
        # Check each expected argument
        score = 0.0
        for key, exp_value in expected.items():
            if key not in predicted:
                continue
            
            pred_value = predicted[key]
            
            # Exact match
            if pred_value == exp_value:
                score += 1.0
            # String comparison (case-insensitive)
            elif str(pred_value).lower().strip() == str(exp_value).lower().strip():
                score += 0.9
            # Numeric comparison with tolerance
            elif self._numeric_match(pred_value, exp_value):
                score += 0.9
            # Partial string match
            elif isinstance(pred_value, str) and isinstance(exp_value, str):
                if pred_value.lower() in exp_value.lower() or exp_value.lower() in pred_value.lower():
                    score += 0.5
        
        return score / len(expected)
    
    def _numeric_match(self, pred, exp, tolerance=0.01) -> bool:
        """Check if two values are numerically equal."""
        try:
            return abs(float(pred) - float(exp)) < tolerance
        except (ValueError, TypeError):
            return False


# =============================================================================
# DATASET
# =============================================================================

def load_xlam_dataset(
    max_examples: Optional[int] = None,
    split: str = "train",
) -> List[Dict[str, Any]]:
    """Load and process xLAM dataset."""
    
    print(f"Loading xLAM dataset...")
    
    dataset = hf_load_dataset(
        "Salesforce/xlam-function-calling-60k",
        split=split,
    )
    
    if max_examples:
        dataset = dataset.select(range(min(max_examples, len(dataset))))
    
    processed = []
    skipped = 0
    
    for example in tqdm(dataset, desc="Processing"):
        try:
            query = example.get("query", "")
            tools_str = example.get("tools", "")
            answers_str = example.get("answers", "")
            
            if not query or not tools_str or not answers_str:
                skipped += 1
                continue
            
            # Parse JSON strings
            tools = json.loads(tools_str) if isinstance(tools_str, str) else tools_str
            answers = json.loads(answers_str) if isinstance(answers_str, str) else answers_str
            
            if not tools or not answers:
                skipped += 1
                continue
            
            # Get first answer (primary function call)
            answer = answers[0] if isinstance(answers, list) else answers
            
            # Format prompt
            prompt = XLAMFormat.format_prompt(query, tools)
            
            processed.append({
                "prompt": prompt,
                "ground_truth": {
                    "name": answer.get("name", ""),
                    "arguments": answer.get("arguments", {}),
                },
                "tools": tools,
                "query": query,
                "all_answers": answers,  # Keep all answers for multi-call scenarios
            })
            
        except Exception as e:
            skipped += 1
            continue
    
    print(f"Loaded {len(processed)} examples")
    print(f"Skipped: {skipped}")
    
    return processed


# =============================================================================
# GRPO CONFIG
# =============================================================================

@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""
    
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    ref_model_name: str = "meta-llama/Llama-3.2-3B-Instruct"
    
    # Training
    num_epochs: int = 1
    batch_size: int = 2
    group_size: int = 4  # Number of responses per prompt
    learning_rate: float = 1e-6
    beta: float = 0.1  # KL penalty coefficient
    
    # Generation
    max_new_tokens: int = 150
    temperature: float = 0.7  # Higher for diversity
    top_p: float = 0.9
    
    # Logging
    log_interval: int = 10
    save_interval: int = 500
    eval_interval: int = 100
    
    # Gradient
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0


# =============================================================================
# GRPO TRAINER
# =============================================================================

class GRPOTrainer:
    """GRPO Trainer for function calling."""
    
    def __init__(
        self,
        model: AutoModelForCausalLM,
        ref_model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        ref_tokenizer: AutoTokenizer,
        reward_fn: XLAMReward,
        config: GRPOConfig,
        device: torch.device = None,
    ):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.ref_tokenizer = ref_tokenizer
        self.reward_fn = reward_fn
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.ref_device = next(ref_model.parameters()).device
        
        # Freeze reference model
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.01,
        )
        
        # Training history
        self.history = {
            "step": [], "loss": [], "policy_loss": [], "kl_loss": [],
            "reward": [], "reward_std": [], "val_reward": [],
        }
        
        print(f"\n📋 Trainer initialized:")
        print(f"   Policy model: {self.device}")
        print(f"   Reference model: {self.ref_device}")
        print(f"   KL beta: {config.beta}")
        print(f"   Temperature: {config.temperature}")
    
    def generate_responses(
        self,
        prompt: str,
        num_responses: int,
    ) -> List[str]:
        """Generate multiple responses for a prompt."""
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self.device)
        
        responses = []
        
        for _ in range(num_responses):
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            responses.append(response)
        
        return responses
    
    def compute_log_probs(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        prompt: str,
        response: str,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute log probability of response given prompt."""
        
        full_text = prompt + response
        
        inputs = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(device)
        
        prompt_inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]
        
        with torch.set_grad_enabled(model.training):
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Get response logits (shifted by 1)
        response_logits = logits[:, prompt_len-1:-1, :]
        response_ids = inputs["input_ids"][:, prompt_len:]
        
        # Compute log probs
        log_probs = F.log_softmax(response_logits, dim=-1)
        
        # Gather token log probs
        token_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=response_ids.unsqueeze(-1),
        ).squeeze(-1)
        
        # Sum and normalize
        return token_log_probs.sum() / max(token_log_probs.shape[1], 1)
    
    def compute_grpo_loss(
        self,
        prompt: str,
        responses: List[str],
        rewards: List[float],
    ) -> Tuple[torch.Tensor, float, float]:
        """Compute GRPO loss with KL penalty."""
        
        # Compute advantages (group normalization)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        mean_reward = rewards_tensor.mean()
        std_reward = rewards_tensor.std() + 1e-8
        advantages = (rewards_tensor - mean_reward) / std_reward
        
        policy_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        kl_loss = torch.tensor(0.0, device=self.device)
        
        for response, advantage in zip(responses, advantages):
            # Policy log prob
            policy_log_prob = self.compute_log_probs(
                self.model, self.tokenizer, prompt, response, self.device
            )
            
            # Reference log prob
            with torch.no_grad():
                ref_log_prob = self.compute_log_probs(
                    self.ref_model, self.ref_tokenizer, prompt, response, self.ref_device
                )
            
            # Policy gradient loss
            policy_loss = policy_loss - advantage.item() * policy_log_prob
            
            # KL divergence
            kl = policy_log_prob - ref_log_prob.to(self.device)
            kl_loss = kl_loss + kl
        
        # Average over group
        n = len(responses)
        policy_loss = policy_loss / n
        kl_loss = kl_loss / n
        
        # Total loss
        total_loss = policy_loss + self.config.beta * kl_loss
        
        return total_loss, policy_loss.item(), kl_loss.item()
    
    def train_step(self, batch: List[Dict]) -> Dict[str, float]:
        """Single training step."""
        
        self.model.train()
        
        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_policy_loss = 0.0
        total_kl_loss = 0.0
        total_reward = 0.0
        total_reward_std = 0.0
        
        for example in batch:
            prompt = example["prompt"]
            ground_truth = example["ground_truth"]
            
            # Generate group of responses
            responses = self.generate_responses(prompt, self.config.group_size)
            
            # Compute rewards
            rewards = [
                self.reward_fn.compute(r, ground_truth)
                for r in responses
            ]
            
            # Compute GRPO loss
            loss, policy_loss, kl_loss = self.compute_grpo_loss(
                prompt, responses, rewards
            )
            
            total_loss = total_loss + loss
            total_policy_loss += policy_loss
            total_kl_loss += kl_loss
            total_reward += sum(rewards) / len(rewards)
            total_reward_std += torch.tensor(rewards).std().item()
        
        n = len(batch)
        return {
            "loss": total_loss.item() / n,
            "policy_loss": total_policy_loss / n,
            "kl_loss": total_kl_loss / n,
            "reward": total_reward / n,
            "reward_std": total_reward_std / n,
            "_loss_tensor": total_loss / n,
        }
    
    def evaluate(self, val_data: List[Dict], max_examples: int = 50) -> float:
        """Evaluate on validation data."""
        
        self.model.eval()
        
        num_examples = min(len(val_data), max_examples)
        total_reward = 0.0
        
        for example in val_data[:num_examples]:
            prompt = example["prompt"]
            ground_truth = example["ground_truth"]
            
            # Generate single response (greedy)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            
            reward = self.reward_fn.compute(response, ground_truth)
            total_reward += reward
        
        return total_reward / num_examples
    
    def save_checkpoint(self, output_dir: str, step: int, final: bool = False):
        """Save model checkpoint."""
        
        save_name = "final" if final else f"step_{step}"
        save_path = os.path.join(output_dir, save_name)
        
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        print(f"  💾 Saved checkpoint to {save_path}")
    
    def save_history(self, output_dir: str):
        """Save training history to CSV."""
        import csv
        
        csv_path = os.path.join(output_dir, "training_history.csv")
        
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.history.keys())
            rows = zip(*self.history.values())
            writer.writerows(rows)
        
        print(f"  📊 Saved history to {csv_path}")
    
    def train(
        self,
        train_data: List[Dict],
        val_data: Optional[List[Dict]] = None,
        output_dir: str = "checkpoints_grpo",
    ):
        """Full training loop."""
        
        os.makedirs(output_dir, exist_ok=True)
        
        num_batches = len(train_data) // self.config.batch_size
        global_step = 0
        
        print(f"\n{'='*60}")
        print(f"Starting GRPO Training on xLAM Dataset")
        print(f"{'='*60}")
        print(f"  Train examples: {len(train_data)}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Group size: {self.config.group_size}")
        print(f"  Epochs: {self.config.num_epochs}")
        print(f"  Total steps: {num_batches * self.config.num_epochs}")
        print(f"{'='*60}\n")
        
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            
            # Shuffle
            import random
            random.shuffle(train_data)
            
            epoch_loss = 0.0
            epoch_reward = 0.0
            
            progress = tqdm(range(num_batches), desc=f"Epoch {epoch + 1}")
            
            for batch_idx in progress:
                start = batch_idx * self.config.batch_size
                end = start + self.config.batch_size
                batch = train_data[start:end]
                
                # Train step
                metrics = self.train_step(batch)
                
                epoch_loss += metrics["loss"]
                epoch_reward += metrics["reward"]
                
                # Backward pass
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    metrics["_loss_tensor"].backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                
                global_step += 1
                
                # Update progress
                progress.set_postfix({
                    "loss": f"{metrics['loss']:.4f}",
                    "reward": f"{metrics['reward']:.4f}",
                    "std": f"{metrics['reward_std']:.4f}",
                })
                
                # Log
                self.history["step"].append(global_step)
                self.history["loss"].append(metrics["loss"])
                self.history["policy_loss"].append(metrics["policy_loss"])
                self.history["kl_loss"].append(metrics["kl_loss"])
                self.history["reward"].append(metrics["reward"])
                self.history["reward_std"].append(metrics["reward_std"])
                self.history["val_reward"].append(0)
                
                if global_step % self.config.log_interval == 0:
                    avg_loss = epoch_loss / (batch_idx + 1)
                    avg_reward = epoch_reward / (batch_idx + 1)
                    print(f"\n  Step {global_step}: loss={avg_loss:.4f}, "
                          f"reward={avg_reward:.4f}, "
                          f"policy_loss={metrics['policy_loss']:.4f}, "
                          f"kl_loss={metrics['kl_loss']:.4f}, "
                          f"reward_std={metrics['reward_std']:.4f}")
                
                # Evaluation
                if val_data and global_step % self.config.eval_interval == 0:
                    val_reward = self.evaluate(val_data)
                    self.history["val_reward"][-1] = val_reward
                    print(f"  📊 Validation reward: {val_reward:.4f}")
                
                # Save
                if global_step % self.config.save_interval == 0:
                    self.save_checkpoint(output_dir, global_step)
                    self.save_history(output_dir)
            
            # End of epoch
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1} Summary:")
            print(f"  Avg Loss: {epoch_loss / num_batches:.4f}")
            print(f"  Avg Reward: {epoch_reward / num_batches:.4f}")
            print(f"{'='*60}")
        
        # Final save
        self.save_checkpoint(output_dir, global_step, final=True)
        self.save_history(output_dir)
        
        print(f"\n✅ Training complete!")
        print(f"   Model saved to: {output_dir}/final")


# =============================================================================
# MAIN
# =============================================================================

def main(args):
    """Main function."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Using device: {device}")
    
    # Load policy model
    print(f"\n📥 Loading policy model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    
    # Load reference model
    print(f"\n📥 Loading reference model: {args.ref_model_name}")
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.ref_model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda:1" if torch.cuda.device_count() > 1 else "cuda:0",
    )
    ref_model.eval()
    
    ref_tokenizer = AutoTokenizer.from_pretrained(args.ref_model_name)
    if ref_tokenizer.pad_token is None:
        ref_tokenizer.pad_token = ref_tokenizer.eos_token
    
    print(f"   Parameters: {sum(p.numel() for p in ref_model.parameters()) / 1e9:.2f}B")
    print(f"   Device: {next(ref_model.parameters()).device}")
    
    # Load dataset
    print("\n📊 Loading xLAM dataset...")
    train_data = load_xlam_dataset(max_examples=args.max_train_examples)
    
    val_data = None
    if args.max_val_examples > 0:
        # Use different slice for validation
        all_data = load_xlam_dataset(max_examples=args.max_train_examples + args.max_val_examples)
        val_data = all_data[args.max_train_examples:]
        train_data = all_data[:args.max_train_examples]
    
    # Config
    config = GRPOConfig(
        model_name=args.model_name,
        ref_model_name=args.ref_model_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        group_size=args.group_size,
        learning_rate=args.learning_rate,
        beta=args.beta,
        temperature=args.temperature,
    )
    
    # Trainer
    reward_fn = XLAMReward(debug=True)
    
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        ref_tokenizer=ref_tokenizer,
        reward_fn=reward_fn,
        config=config,
        device=device,
    )
    
    # Train
    trainer.train(
        train_data=train_data,
        val_data=val_data,
        output_dir=args.output_dir,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO Training on xLAM Dataset")
    
    parser.add_argument("--train", action="store_true", help="Run training")
    parser.add_argument("--model-name", type=str, 
                        default="/home/jovyan/llama3.2-1B-Instruct",
                        help="Policy model (LLAMA3.2 1B insturct)")
    parser.add_argument("--ref-model-name", type=str,
                        default="/home/jovyan/llama3.2-3B-Instruct",
                        help="Reference model (stronger teacher)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Generation temperature (higher = more diversity)")
    parser.add_argument("--max-train-examples", type=int, default=5000)
    parser.add_argument("--max-val-examples", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default="checkpoints_grpo")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    if args.train:
        main(args)
    else:
        print("Use --train to start training")
        print("\nExample:")
        print("  python train_grpo_xlam.py --train --model-name /home/jovyan/llama3.2-1B-Instruct")