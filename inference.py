#!/usr/bin/env python3
"""
Inference script for LLaMA Tool Router

Usage:
    python inference.py --query "Find flights from NYC to London"
    python inference.py --interactive
"""

import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name: str = "debashis/llama-1b-tool-router-grpo"):
    """Load model and tokenizer."""
    print(f"Loading model: {model_name}")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Model loaded on {model.device}")
    return model, tokenizer


def format_prompt(query: str, tools: list) -> str:
    """Format prompt with tools."""
    tools_text = ""
    for i, tool in enumerate(tools, 1):
        tools_text += f"{i}. {tool['name']}\n"
        tools_text += f"   Description: {tool['description']}\n"
        tools_text += f"   Parameters: {', '.join(tool['parameters'])}\n"
    
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a function calling assistant. Based on the user's query, call the appropriate function with correct arguments.

Available functions:
{tools_text}
Respond with a JSON object: {{"name": "function_name", "arguments": {{"param1": "value1"}}}}

Only output JSON.<|eot_id|><|start_header_id|>user<|end_header_id|>

{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
    return prompt


def call_tool(model, tokenizer, query: str, tools: list) -> str:
    """Generate tool call from query."""
    prompt = format_prompt(query, tools)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return response.strip()


# Example tool sets
EXAMPLE_TOOLS = {
    "travel": [
        {"name": "search_flights", "description": "Search for available flights",
         "parameters": ["origin", "destination", "date"]},
        {"name": "book_hotel", "description": "Book a hotel room",
         "parameters": ["city", "checkin", "checkout", "guests"]},
        {"name": "rent_car", "description": "Rent a car",
         "parameters": ["location", "pickup_date", "return_date"]},
    ],
    "productivity": [
        {"name": "send_email", "description": "Send an email",
         "parameters": ["to", "subject", "body"]},
        {"name": "create_event", "description": "Create calendar event",
         "parameters": ["title", "date", "time", "duration"]},
        {"name": "set_reminder", "description": "Set a reminder",
         "parameters": ["message", "time"]},
    ],
    "finance": [
        {"name": "get_stock_price", "description": "Get current stock price",
         "parameters": ["symbol"]},
        {"name": "convert_currency", "description": "Convert between currencies",
         "parameters": ["amount", "from_currency", "to_currency"]},
        {"name": "calculate_mortgage", "description": "Calculate mortgage payment",
         "parameters": ["principal", "interest_rate", "years"]},
    ],
}


def interactive_mode(model, tokenizer):
    """Run interactive query mode."""
    print("\n" + "="*60)
    print("Interactive Tool Calling Mode")
    print("="*60)
    print("\nAvailable tool sets: travel, productivity, finance")
    print("Type 'quit' to exit, 'tools' to change tool set\n")
    
    current_tools = EXAMPLE_TOOLS["travel"]
    current_set = "travel"
    
    while True:
        query = input(f"\n[{current_set}] Enter query: ").strip()
        
        if query.lower() == 'quit':
            print("Goodbye!")
            break
        elif query.lower() == 'tools':
            print(f"Available: {list(EXAMPLE_TOOLS.keys())}")
            new_set = input("Select tool set: ").strip()
            if new_set in EXAMPLE_TOOLS:
                current_tools = EXAMPLE_TOOLS[new_set]
                current_set = new_set
                print(f"Switched to {new_set} tools")
            else:
                print("Invalid tool set")
            continue
        elif not query:
            continue
        
        print("\nGenerating tool call...")
        result = call_tool(model, tokenizer, query, current_tools)
        
        print(f"\n📤 Response: {result}")
        
        # Try to parse and pretty print
        try:
            parsed = json.loads(result.replace("```json", "").replace("```", "").strip())
            print(f"\n✅ Parsed:")
            print(f"   Function: {parsed.get('name', 'N/A')}")
            print(f"   Arguments: {json.dumps(parsed.get('arguments', {}), indent=2)}")
        except:
            print("⚠️ Could not parse as JSON")


def main():
    parser = argparse.ArgumentParser(description="Tool Router Inference")
    parser.add_argument("--model", type=str, default="debashis/llama-1b-tool-router-grpo",
                        help="Model name or path")
    parser.add_argument("--query", type=str, default=None,
                        help="Single query to process")
    parser.add_argument("--tools", type=str, default="travel",
                        choices=["travel", "productivity", "finance"],
                        help="Tool set to use")
    parser.add_argument("--interactive", action="store_true",
                        help="Run in interactive mode")
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model)
    
    if args.interactive:
        interactive_mode(model, tokenizer)
    elif args.query:
        tools = EXAMPLE_TOOLS[args.tools]
        result = call_tool(model, tokenizer, args.query, tools)
        print(f"\nQuery: {args.query}")
        print(f"Tools: {args.tools}")
        print(f"Response: {result}")
    else:
        # Demo mode
        print("\n" + "="*60)
        print("Demo: Tool Calling Examples")
        print("="*60)
        
        demos = [
            ("travel", "Find flights from San Francisco to Tokyo on March 15th"),
            ("productivity", "Send an email to john@example.com about the quarterly report"),
            ("finance", "What's the monthly payment for a $500,000 mortgage at 7% for 30 years?"),
        ]
        
        for tool_set, query in demos:
            tools = EXAMPLE_TOOLS[tool_set]
            result = call_tool(model, tokenizer, query, tools)
            print(f"\n[{tool_set.upper()}]")
            print(f"Query: {query}")
            print(f"Response: {result}")
            print("-" * 40)


if __name__ == "__main__":
    main()
