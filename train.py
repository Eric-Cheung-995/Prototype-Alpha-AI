import os 
import torch
import math
import csv
import random
import torch.nn as nn
import torch.optim as optim
import subprocess
from torchvision import datasets, transforms
import re 
from ai_model import SimpleAI
from DeltaAIFunctions import DeltaAIFunctions
from BetaAdapter import BetaAdapter
from sequence_patterns import generate_pattern, to_tensor
from BetaConfig import AI_INPUT_SIZE
from vocab_manager import VocabManager
from seq2seq_model import Seq2SeqHTML
from difflib import SequenceMatcher
from bpe_tokenizer import BPETokenizer
#from DeltaAIFunctions import save_ai, load_ai



def TrainSequence(dataset_name, data_path, batch_size=16,
                  epochs_init=20, epochs_opt=200):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading sequence dataset...")

    sequences = []
    labels = []
    
    vocab_manager = VocabManager(f"{dataset_name}_vocab.pth")
    
    
    # First pass: collect tokens ONLY (no indexing yet)
    all_tokens = set()
    
    with open(data_path, "r") as f:
        for line in f:
            if "->" in line:
                seq, label = line.strip().split("->")
                tokens = [x.strip() for x in seq.split(",")]
                all_tokens.update(tokens)
                all_tokens.add(label.strip())
    
    token_to_index = vocab_manager.load_or_create()
    

    index_to_token = vocab_manager.index_to_token

    # ----------------------
    # Encode dataset
    # ----------------------
    with open(data_path, "r") as f:
        for line in f:
            if "->" in line:
                seq, label = line.strip().split("->")

                tokens = [x.strip() for x in seq.split(",")]

                encoded_seq = [
                    token_to_index[t]
                    for t in tokens
                    if t in token_to_index
                ]
                
                label = label.strip()

                if label not in token_to_index:
                    continue  # skip this training sample
                
                encoded_label = token_to_index[label]
                sequences.append(encoded_seq)
                labels.append(encoded_label)

    print("Sequences:", len(sequences))

    # ----------------------
    # Model
    # ----------------------
    vocab_size = len(token_to_index)
    model = SimpleAI(
        input_size=1024,
        num_classes=vocab_size,
        vocab_size=vocab_size,
        embed_dim=64
    )

    manager = DeltaAIFunctions()
    model_path = f"ai_model_{dataset_name}.pth"

    try:
        model = manager.load(model, model_path, training=True)
        epochs = epochs_opt
        print("Loaded existing model")
    except Exception as e:
        print("New model:", e)
        epochs = epochs_init

    model = model.to(device)
    
    
    if model.embedding.num_embeddings != vocab_size:
        raise RuntimeError(
            f"Vocab mismatch! Model expects {model.embedding.num_embeddings}, "
            f"but vocab has {vocab_size}"
        )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    # ----------------------
    # Training
    # ----------------------
    for epoch in range(epochs):
        total_loss = 0

        for seq, label in zip(sequences, labels):

            # IMPORTANT: LONG tensor for embedding
            x = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(device)
            y = torch.tensor([label]).to(device)

            optimizer.zero_grad()

            output, _ = model(x)

            loss = criterion(output, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss / len(sequences)}")

    manager.save(model, model_path)

def TrainDataset(dataset_name, data_path, batch_size=16, epochs_init=20, epochs_opt=200, augment=False): 
    print("Sart") 
    """ Unified training function for any dataset. 
    Parameters: dataset_name (str): Identifier for saving/loading model (e.g., "numbers" or "shapes") 
    data_path (str): Folder with training images 
    batch_size (int): Batch size for training 
    epochs_init (int): Number of epochs if starting fresh 
    epochs_opt (int): Number of epochs if fine-tuning / optimizing 
    augment (bool): Whether to apply augmentation (for optimization) """ 
    
    print("Begin") 
    print("See if GPU is available") 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    print("Ready Transformation") 
    # Transforms 
    transform_list = [transforms.Grayscale(), transforms.Resize((28, 28))] 
    if augment: 
        transform_list += [ 
            transforms.RandomRotation(15), 
            transforms.RandomAffine(0, translate=(0.1, 0.1)) 
        ] 
        
    transform_list.append(transforms.ToTensor()) 
    transform = transforms.Compose(transform_list) 
    
    print("Get Dataset") 
    
    # Dataset and DataLoader 
    
    train_dataset = datasets.ImageFolder(root=data_path, transform=transform) 
    class_names = train_dataset.classes 
    print(f"{dataset_name.capitalize()} - Number of training images:", len(train_dataset)) 
    print("Classes:", class_names) 
    print("Class Index:", train_dataset.class_to_idx) 
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True) 
    
    input_size = 28*28 
    model = SimpleAI(input_size=AI_INPUT_SIZE, num_classes=len(class_names)) 
    manager = DeltaAIFunctions() 
    
    model_path = f"ai_model_{dataset_name}.pth"
    
    
    try: 
        model = manager.load(model, model_path, training=True) 
        print("Loaded existing model") 
        epochs = epochs_opt 
    except Exception as e: 
        print("Creating new model") 
        print("Reason:", e) 
        epochs = epochs_init 
    
    model = model.to(device) 
    
    criterion = nn.CrossEntropyLoss() 
    
    optimizer = optim.Adam(model.parameters(), lr=0.0005) 
    
    for epoch in range(epochs): 
        running_loss = 0.0 
        for images, labels in train_loader: 
            images, labels = images.to(device), labels.to(device) 
            # NEW — Vision Adapter 
            images = BetaAdapter.vision_adapter(images) 
            optimizer.zero_grad() 
            outputs, _ = model(images) 
            loss = criterion(outputs, labels) 
            
            loss.backward() 
            optimizer.step() 
            running_loss += loss.item() 
        print(f"Epoch {epoch+1}, Loss: {running_loss / len(train_loader)}") 
    manager.save(model, model_path)




def _load_html_files(folder_path):
    data = []

    for file_name in os.listdir(folder_path):
        if file_name.endswith(".txt") or file_name.endswith(".html"):
            with open(os.path.join(folder_path, file_name), "r", encoding="utf-8") as f:
                content = f.read()

            if "OUTPUT:" in content:
                inp, out = content.split("OUTPUT:")
                inp = inp.replace("INPUT:", "").strip()
                out = out.strip()
                data.append((inp, out))

    return data

def _tokenize(text):
    text = re.sub(r'(<[^>]+>)', r' \1 ', text)
    return text.split()

def char_tokenize(text):
    return list(text)

def generate_training_data(jar_path, difficulty, num_files):
    subprocess.run([
        "java",
        "-jar",
        jar_path,
        str(difficulty),
        str(num_files)
    ])
    
def exact_match(pred_text, tgt):
    return int(pred.strip() == target.strip())


def generate_sequence(model, input_tensor, sos_token, eos_token, max_len, device):
    model.eval()

    generated = [sos_token]

    with torch.no_grad():
        for _ in range(max_len):
            decoder_input = torch.tensor([generated], dtype=torch.long).to(device)

            output = model(input_tensor, decoder_input)

            next_token = output[:, -1, :].argmax(dim=-1).item()

            if next_token == eos_token:
                break

            generated.append(next_token)

    return generated[1:]  # remove SOS


def beam_search_generate(model, input_tensor, sos_token, eos_token, device, beam_size=3, max_len=50):
    model.eval()

    with torch.no_grad():

        # Each beam: (sequence, score, decoder_input)
        beams = [([sos_token], 0.0, torch.tensor([[sos_token]], device=device))]

        completed = []

        for _ in range(max_len):

            new_beams = []

            for seq, score, dec_input in beams:

                output = model(input_tensor, dec_input)
                logits = output[:, -1, :]
                log_probs = torch.log_softmax(logits, dim=-1)

                topk = torch.topk(log_probs, beam_size)

                for i in range(beam_size):
                    token = topk.indices[0, i].item()
                    token_score = topk.values[0, i].item()

                    new_seq = seq + [token]
                    new_score = score + token_score

                    new_dec_input = torch.cat(
                        [dec_input, torch.tensor([[token]], device=device)],
                        dim=1
                    )

                    if token == eos_token:
                        completed.append((new_seq, new_score))
                    else:
                        new_beams.append((new_seq, new_score, new_dec_input))

            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]

            if not beams:
                break

        # If nothing completed, use best partial
        if completed:
            best_seq = max(completed, key=lambda x: x[1])[0]
        else:
            best_seq = beams[0][0]

        return best_seq[1:]  # remove SOS


def TrainHTMLRemoval(model_name, training_folder):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------
    # BPE TOKENIZER (single source of truth)
    # ----------------------
    bpe = BPETokenizer("vocab.json", "merges.txt")

    token_to_index = bpe.token_to_index
    index_to_token = bpe.index_to_token

    vocab_size = len(token_to_index)

    sos_token = token_to_index["<SOS>"]
    eos_token = token_to_index["<EOS>"]
    pad_token = token_to_index["<PAD>"]


    # ----------------------
    # MODEL (IMPORTANT FIX HERE)
    # ----------------------
    model = Seq2SeqHTML(
        vocab_size=vocab_size,
        sos_token=sos_token,
        eos_token=eos_token
    ).to(device)

    manager = DeltaAIFunctions()
    model_path = f"ai_model_{model_name}.pth"

    try:
        model = manager.load(model, model_path, training=True)
        print("Loaded existing model")
        model_loaded = True
    except:
        print("New model")
        model_loaded = False

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=pad_token,
        reduction='none'
    )

    epochs = 500 if model_loaded else 200

    # ----------------------
    # TRAINING
    # ----------------------
    model.train()

    epoch_exact_matches = 0
    epoch_token_accuracy = 0
    epoch_samples = 0
    min_epoch_exact = 1
    consecutive_passes = 0
   
    difficulty = 1
    max_difficulty = 20
    num_files = 100
    jar_path = "Alpha3.jar"
    
    
    for epoch in range(epochs):
        min_token_acc = 1
        print(f"\n===== EPOCH {epoch} | Difficulty {difficulty} =====")

        #generate_training_data(jar_path, difficulty, num_files)
        REGEN_INTERVAL = 2  # key knob
        
        if epoch % REGEN_INTERVAL == 0:
        
            # 20% chance to include easier data
            if random.random() < 0.2:
                lower_diff = max(1, difficulty - 1)
                current_diff = lower_diff
            else:
                current_diff = difficulty
        
            print(f"Generating data at difficulty {current_diff}")
            generate_training_data(jar_path, current_diff, num_files)
        
        
        
        
        # ----------------------
        # Load training data
        # ----------------------
        training_pairs = []
    
        for file in os.listdir(training_folder):
            path = os.path.join(training_folder, file)
        
            with open(path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f.readlines()]
        
                input_text = None
                output_text = None
        
                for line in lines:
        
                    if not line:
                        continue
        
                    if line == "INPUT:":
                        input_text = None
        
                    elif line == "OUTPUT:":
                        output_text = None
        
                    elif input_text is None:
                        input_text = line
        
                    elif output_text is None:
                        output_text = line
                        training_pairs.append((file, input_text, output_text))
        
        random.shuffle(training_pairs)
        
        
        # ----------------------
        # ZERO-SHOT EVALUATION
        # ----------------------
        model.eval()
        
        zero_shot_exact = 0
        zero_shot_token_acc = 0
        zero_shot_samples = 0
        
        eval_subset = training_pairs[:min(30, len(training_pairs))]
        
        # make sure this is defined before the loop
        zero_shot_last_token = 0
        
        for file, inp, tgt in eval_subset:
        
            # Encode input
            input_indices = bpe.encode(inp)
        
            input_tensor = torch.tensor([input_indices], dtype=torch.long).to(device)
        
            # Generate WITHOUT teacher forcing
            pred_tokens = beam_search_generate(
                model,
                input_tensor,
                sos_token,
                eos_token,
                device,
                beam_size=3,
                max_len=len(input_indices) + 5
            )
        
            clean_tokens = []
            for t in pred_tokens:
                if t == eos_token:
                    break
                clean_tokens.append(t)
            
            pred_text = bpe.decode(clean_tokens)
        
            # ----------------------
            # METRICS
            # ----------------------
            exact_match = int(pred_text.strip() == tgt.strip())
        
            target_tokens = tgt.split()
            pred_tokens_split = pred_text.split()
        
            # Token accuracy (safe zip)
            token_acc = SequenceMatcher(
                    None,
                    target_tokens,
                    pred_tokens_split
                ).ratio()
        
            # ----------------------
            # LAST TOKEN ACCURACY (NEW)
            # ----------------------
            last_token_correct = 0
        
            if len(pred_tokens_split) > 0 and len(target_tokens) > 0:
                if pred_tokens_split[-1] == target_tokens[-1]:
                    last_token_correct = 1
        
            # ----------------------
            # ACCUMULATE
            # ----------------------
            zero_shot_exact += exact_match
            zero_shot_token_acc += token_acc
            zero_shot_last_token += last_token_correct
            zero_shot_samples += 1      
            print("\n--- ZERO-SHOT DEBUG ---")
            print("File:   ", file)
            print("Input:  ", inp)
            print("Target: ", tgt)
            print("Output: ", pred_text)
            print(f"Exact Match: {exact_match}")
            print(f"Token Acc:   {token_acc:.2f}")
            print(f"Last Token Acc: {last_token_correct}")
            print(f"Difficulty:  {difficulty:.4f}")
            print("-----------------------")
        avg_last_token = zero_shot_last_token / max(1, zero_shot_samples)
        avg_zero_shot_exact = zero_shot_exact / max(1, zero_shot_samples)
        avg_zero_shot_token = zero_shot_token_acc / max(1, zero_shot_samples)
        
        
        print("\n===== ZERO-SHOT PERFORMANCE =====")
        print(f"ZS Exact Match: {avg_zero_shot_exact:.4f}")
        print(f"ZS Token Acc:   {avg_zero_shot_token:.4f}")
        print(f"ZS Last Token Acc: {avg_last_token:.4f}")
        print("=================================\n")
        
        model.train()
        total_loss = 0

        for file, inp, tgt in training_pairs:
            input_indices = bpe.encode(inp)
            target_indices = [sos_token] + bpe.encode(tgt) + [eos_token]
        
            # Tensors (RESTORED - REQUIRED)
            input_tensor = torch.tensor([input_indices], dtype=torch.long).to(device)
            target_tensor = torch.tensor([target_indices], dtype=torch.long).to(device)
        
            decoder_input = target_tensor[:, :-1]
            decoder_target = target_tensor[:, 1:]
        
            optimizer.zero_grad()
        
            # ----------------------
            # SCHEDULED SAMPLING
            # ----------------------
            use_model_pred_prob = min(0.5, epoch / 200)
        
            decoder_input_modified = decoder_input.clone()
        
            if random.random() < use_model_pred_prob:
                with torch.no_grad():
                    partial_output = model(input_tensor, decoder_input)
                    pred_tokens = partial_output.argmax(dim=-1)
        
                seq_len = decoder_input_modified.shape[1]

                for i in range(1, seq_len):
                
                    # Less corruption near the end
                    position_ratio = i / seq_len
                
                    corruption_prob = 0.3 * (1.0 - position_ratio)
                
                    if random.random() < corruption_prob:
                        decoder_input_modified[0, i] = pred_tokens[0, i-1]
        
            # ----------------------
            # FORWARD
            # ----------------------
            output = model(input_tensor, decoder_input_modified)

            # ----------------------
            # TOKEN LOSS
            # ----------------------
            loss_raw = criterion(
                output.reshape(-1, output.shape[-1]),
                decoder_target.reshape(-1)
            )
            
            # ----------------------
            # EOS WEIGHTING
            # ----------------------
            weights = torch.ones_like(
                decoder_target,
                dtype=torch.float,
                device=device
            )
            
            # Increase weight on final token (EOS)
            weights[:, -1] = 3.0
            
            # Flatten weights
            weights = weights.reshape(-1)
            
            # Weighted mean loss
            loss = (loss_raw * weights).mean()
        
            # ----------------------
            # LAST TOKEN BOOST
            # ----------------------
            last_logits = output[:, -1, :]
            last_targets = decoder_target[:, -1]
            
            last_loss = torch.nn.functional.cross_entropy(
                last_logits,
                last_targets
            )
            
            loss = loss + (0.5 * last_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
            total_loss += loss.item()
        
            # ----------------------
            # REAL INFERENCE DEBUG (FIXED)
            # ----------------------
            with torch.no_grad():
                pred_tokens = generate_sequence(
                    model,
                    input_tensor,
                    sos_token,
                    eos_token,
                    max_len=len(input_indices) + 5,
                    device=device
                )
        
                pred_text = bpe.decode(pred_tokens)
        
                # METRICS (RECALCULATED CORRECTLY)
                exact_match = int(pred_text.strip() == tgt.strip())
        
                target_tokens = tgt.split()
                pred_tokens_split = pred_text.split()
        
                

                token_acc = SequenceMatcher(
                    None,
                    target_tokens,
                    pred_tokens_split
                ).ratio()
        
                # ACCUMULATE (RESTORED)
                epoch_exact_matches += exact_match
                epoch_token_accuracy += token_acc
                epoch_samples += 1
        
            print("\n--- SAMPLE DEBUG ---")
            print("File:   ", file)
            print("Input:  ", inp)
            print("Target: ", tgt)
            print("Output: ", pred_text)
            print(f"Exact Match: {exact_match}")
            print(f"Token Acc:   {token_acc:.2f}")
            print(f"Difficulty:  {difficulty:.4f}")
            print("--------------------")                        
            print(f"Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")
            
            
        avg_exact_match = epoch_exact_matches / max(1, epoch_samples)
        avg_token_acc = epoch_token_accuracy / max(1, epoch_samples)
        avg_loss = total_loss / max(1, epoch_samples)
        
        
                #pass check
        
        if (
            avg_exact_match >= 0.60 and
            avg_token_acc >= 0.90
        ):
            consecutive_passes += 1
        else:
            consecutive_passes = 0
        
        if (
            avg_exact_match >= 0.90 and
            avg_token_acc >= 0.80 and
            consecutive_passes >= 3
        ):
            if difficulty < max_difficulty:
                difficulty += 1
                consecutive_passes = 0
                print(f"🔥 ADVANCING TO DIFFICULTY {difficulty}")
                
                
        print("\n===== EPOCH SUMMARY =====")
        print(f"Exact Match Rate: {avg_exact_match:.4f}")
        print(avg_exact_match >= 0.90)
        print(f"Avg Token Acc:    {avg_token_acc:.4f}")
        print(avg_token_acc >= 0.80)
        print(f"Avg Loss:         {avg_loss:.4f}")
        print(f"Min Exact:         {min_epoch_exact:.4f}")
        print(f"Consecutive Passes:         {consecutive_passes:.4f}")
        print(f"Difficulty:         {difficulty:.4f}")
        print("========================\n")
        print(f"{avg_exact_match:.4f}, {avg_token_acc:.4f}, {consecutive_passes:.4f}")
        torch.save(model.state_dict(), f"ai_model_{model_name}_holder.pth")
        print(f"{avg_exact_match:.4f}, {avg_token_acc:.4f}, {consecutive_passes:.4f}")
        file_exists = os.path.isfile("training_log.csv")
        print(f"{avg_exact_match:.4f}, {avg_token_acc:.4f}, {consecutive_passes:.4f}")
        with open("training_log.csv", "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Zero-Shot Exact Match", "Zero-Shot Token Accuracy", "Zero-Shot Last Token Accuracy", "Exact Match Rate", "Avg Token Acc", "Avg Loss", "Min Exact", "Consecutive Passes", "Difficulty"])
            writer.writerow([avg_zero_shot_exact, avg_zero_shot_token, avg_last_token, avg_exact_match, avg_token_acc, avg_loss, min_epoch_exact, consecutive_passes, difficulty])


                
                
        # Reset counters for next epoch
        epoch_exact_matches = 0
        epoch_token_accuracy = 0
        epoch_samples = 0
        min_epoch_exact = 1
        
    torch.save(model.state_dict(), f"ai_model_{model_name}.pth")
    print("Training complete")
    
    
if __name__ == "__main__":
    #print("Hello World")
    #NumberInitialization()
    #TrainDataset("numbers", "./TrainingNumbers")
    #TrainDataset("shapes", "./TrainingShapes", augment=True)
    #TrainDataset("mixed", "./TrainingMixed", augment=True)
    #TrainSequence("Patterns", "Patterns/patterns.txt")
    
    TrainHTMLRemoval("HTML", "TrainingHTML")