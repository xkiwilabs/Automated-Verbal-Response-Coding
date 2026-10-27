### llmCoder.py
import argparse
import pandas as pd
import time
import os
from tqdm import tqdm
from dotenv import load_dotenv
from models import get_model, extract_label
from datetime import datetime
import json

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Classify participant responses using different LLMs"
    )
    parser.add_argument(
        '--model_name', required=True,
        help="Display name for the model (used in metadata only)"
    )
    parser.add_argument(
        '--model_provider', required=True,
        choices=['openai', 'anthropic', 'google', 'vllm', 'ollama', 'typesafe', 'typesafe-pred'],
        help="Provider of the model"
    )
    parser.add_argument(
        '--model_version', required=True,
        help="Concrete model id passed to the provider "
             "(e.g. gpt-4o-mini, claude-opus-4-5, gemini-1.5-pro-latest, "
             "small / large for vllm, llama3 for ollama)"
    )
    parser.add_argument(
        '--input-csv', default='response_data.csv',
        help="Path to the input CSV file containing a 'Transcription' column"
    )
    parser.add_argument(
        '--instructions-file', default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'codebook', 'coder_instructions.md'),
        help="Path to the markdown file with instructions for the LLM."
    )
    parser.add_argument(
        '--classes-string', default='Drink, Pour, Clear, Eat, Object-Action, Actor-Movement, Multiple, Other',
        help="Comma-separated list of classes for intent classification."
    )
    parser.add_argument(
        '--ollama-host', default=None,
        help="Ollama server URL (for local models via ollama)"
    )
    parser.add_argument(
        '--num-response-to-code', default='all',
        help="Number of responses to code, default is all"
    )
    parser.add_argument(
        '--start-from-row', type=int, default=1,
        help="Row number to start coding from (1-indexed). Default is 1."
    )
    parser.add_argument(
        '--resume-csv', default=None,
        help="Path to an existing output CSV file to resume classification from"
    )
    args = parser.parse_args()

    # Load instructions
    with open(args.instructions_file, 'r', encoding='utf-8') as f:
        instructions = f.read()

    # Output directory "llm_coded_results": check if exists, create if not
    output_dir = "llm_coded_results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Define predictable output filename
    base_name = os.path.splitext(os.path.basename(args.input_csv))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_filename = f"{base_name}_{args.model_version}_classified_{timestamp}.csv"
    out_filename = os.path.join(output_dir, out_filename)

    # Update metadata file ---
    info_file = os.path.join(output_dir, "llm_coder_info.json")
    if os.path.exists(info_file):
        with open(info_file, 'r', encoding='utf-8') as f:
            info = json.load(f)
    else:
        info = {}
    
    # Normalize provider for display and metadata purposes
    provider_map = {
        'openai': 'OpenAI',
        'anthropic': 'Anthropic',
        'google': 'Google',
        'vllm': 'vLLM',
        'ollama': 'Ollama'
    }
    model_provider = provider_map.get(args.model_provider.lower(), args.model_provider.title())

    # Use max existing suffix + 1 (not len+1) so pruned entries don't cause key collisions.
    existing_nums = [int(k.split('_')[-1]) for k in info if k.startswith('llm_coding_')]
    next_num = (max(existing_nums) + 1) if existing_nums else 1
    meta_key = f"llm_coding_{next_num:03d}"
    info[meta_key] = {
        "model_name": args.model_name,
        "model_version": args.model_version,
        "model_provider": model_provider,
        "input_file": args.input_csv,
        "instructions_file": args.instructions_file,
        "output_file": os.path.basename(out_filename),
        "date_time": timestamp
    }
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=4)

    # Instantiate the chosen model
    llm = get_model(
        provider=args.model_provider,
        model_version=args.model_version,
        instructions=instructions,
        ollama_host=args.ollama_host,
    )

    # Parse class list once, used for label extraction from raw responses
    class_list = [c.strip() for c in args.classes_string.split(',') if c.strip()]

    # Load data: use resume_csv if provided, else resume if default output exists, or start new
    if args.resume_csv:
        resume_file_path = os.path.join(output_dir, args.resume_csv)
        if os.path.exists(resume_file_path):
            print(f"[INFO] Resuming from provided output file: {resume_file_path}")
            df = pd.read_csv(resume_file_path, encoding='utf-8')
            out_filename = resume_file_path
        else:
            raise FileNotFoundError(f"Resume file not found: {args.resume_csv}")
    elif os.path.exists(out_filename):
        print(f"[INFO] Output file found. Resuming from: {out_filename}")
        df = pd.read_csv(out_filename, encoding='utf-8')
    else:
        print(f"[INFO] Starting new classification job for {args.input_csv}.")
        df = pd.read_csv(args.input_csv, encoding='utf-8')

    # Ensure the classification columns exist
    if 'Class' not in df.columns:
        df['Class'] = pd.NA
    if 'Raw_Response' not in df.columns:
        df['Raw_Response'] = pd.NA

    if 'Transcription' not in df.columns:
        raise ValueError("Input CSV must contain a 'Transcription' column.")

    # Limit number of responses if specified
    if args.num_response_to_code != 'all':
        try:
            num_to_code = int(args.num_response_to_code)
            df = df.head(num_to_code)
            print(f"[INFO] Processing the first {num_to_code} responses as requested.")
        except ValueError:
            print(f"[WARNING] --num-response-to-code must be an integer or 'all'. Proceeding with all responses.")

    # Get Classifications from LLM
    total_to_process = len(df)
    already_done = df['Class'].notna().sum()
    
    print(f"[INFO] Starting classification of {total_to_process} responses using '{args.model_version}'.")
    if already_done > 0:
        print(f"[INFO] {already_done} responses are already classified.")

    # Convert 1-indexed start_from_row to 0-indexed for pandas
    start_index = args.start_from_row - 1

    with tqdm(total=total_to_process, desc="Classifying", unit="response", initial=0) as pbar:
        for index, row in df.iterrows():
            # Fast-forward progress bar to our current state
            if pbar.n < index:
                pbar.update(index - pbar.n)

            # Skip rows before the specified start row
            if index < start_index:
                continue

            # Skip rows that are already classified
            if pd.notna(row['Class']):
                pbar.set_postfix_str(f"Skipping row {index + 1} (already classified)")
                pbar.update(1) # Still need to update progress bar
                continue

            text = row['Transcription']
            # Handle cases where transcription might be empty
            if pd.isna(text):
                label = "No_Transcription"
                raw = ""
            else:
                raw = llm.classify_intent(classes_string=args.classes_string, transcription=text)
                label = extract_label(raw, class_list)

            # Update DataFrame and save incrementally
            df.loc[index, 'Class'] = label
            df.loc[index, 'Raw_Response'] = raw
            df.to_csv(out_filename, index=False, encoding='utf-8')

            pbar.set_postfix_str(f"Row {index + 1}: '{label}'")
            pbar.update(1)
            # Respect model-specific rate limits
            time.sleep(llm.rate_limit_delay)
        
        # Ensure the progress bar completes fully
        if pbar.n < total_to_process:
            pbar.update(total_to_process - pbar.n)


    print(f"\n[INFO] Classification complete. Results saved to {out_filename}")


if __name__ == '__main__':
    main()