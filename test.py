import torch
import re
from PIL import Image
from torchvision import transforms, datasets
from ai_model import SimpleAI
from DeltaAIFunctions import DeltaAIFunctions
from BetaAdapter import BetaAdapter   # NEW
from BetaConfig import AI_INPUT_SIZE
from vocab_manager import VocabManager
from seq2seq_model import Seq2SeqHTML
from bpe_tokenizer import BPETokenizer


def TestPictures():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ----------------------
    # Get class count from dataset
    # ----------------------
    dataset = datasets.ImageFolder("TrainingMixed")
    num_classes = len(dataset.classes)
    
    # ----------------------
    # Load model
    # ----------------------
    manager = DeltaAIFunctions()
    model = SimpleAI(input_size=AI_INPUT_SIZE, num_classes=num_classes)
    
    model = manager.load(model, "ai_model_mixed.pth")
    model = model.to(device)
    model.eval()
    
    # ----------------------
    # Load image
    # ----------------------
    img = Image.open("Number.png").convert("L")
    img = img.resize((28, 28))
    
    transform = transforms.ToTensor()
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # ----------------------
    # Adapter (NEW)
    # ----------------------
    img_tensor = BetaAdapter.vision_adapter(img_tensor)
    
    # ----------------------
    # Predict
    # ----------------------
    with torch.no_grad():
        output, _ = model(img_tensor)
        predicted_index = torch.argmax(output, dim=1).item()
        predicted_label = dataset.classes[predicted_index]
    
    print("Prediction:", predicted_label)


import torch
from ai_model import SimpleAI
from DeltaAIFunctions import DeltaAIFunctions
from BetaAdapter import BetaAdapter


def TestSequence(dataset_name, sequence):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------
    # Load Vocabulary
    # ----------------------
    vocab_manager = VocabManager(f"{dataset_name}_vocab.pth")
    token_to_index = vocab_manager.load_or_create()
    index_to_token = vocab_manager.index_to_token

    vocab_size = len(token_to_index)
    print("Classes:", vocab_size)

    # ----------------------
    # Load Model
    # ----------------------
    manager = DeltaAIFunctions()

    model = SimpleAI(
        input_size=1024,
        num_classes=vocab_size,
        vocab_size=vocab_size,
        embed_dim=64
    )

    model = manager.load(model, f"ai_model_{dataset_name}.pth")
    model = model.to(device)
    model.eval()

    # ----------------------
    # Encode Input Sequence
    # ----------------------
    tokens = [x.strip() for x in sequence.split(",")]

    encoded = [
        token_to_index[t]
        for t in tokens
        if t in token_to_index
    ]

    x = torch.tensor(encoded, dtype=torch.long).unsqueeze(0).to(device)

    # Adapter
    x = BetaAdapter.sequence_adapter(x)

    # ----------------------
    # Predict
    # ----------------------
    with torch.no_grad():
        output, _ = model(x)
        predicted_index = torch.argmax(output, dim=1).item()

    predicted_token = index_to_token[predicted_index]

    print("Input:", sequence)
    print("Prediction:", predicted_token)
    
    
def _tokenize(text):
    text = re.sub(r'(<[^>]+>)', r' \1 ', text)
    return text.split()


def char_tokenize(text):
    return list(text)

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


def TestHTMLRemoval(model_name, file_path, max_len=200):

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------
    # TOKENIZER
    # ----------------------
    bpe = BPETokenizer("vocab.json", "merges.txt")

    token_to_index = bpe.token_to_index

    sos_token = token_to_index["<SOS>"]
    eos_token = token_to_index["<EOS>"]

    # ----------------------
    # LOAD MODEL
    # ----------------------
    model = Seq2SeqHTML(
        vocab_size=len(token_to_index),
        sos_token=sos_token,
        eos_token=eos_token
    ).to(device)

    model.load_state_dict(
        torch.load(f"ai_model_{model_name}.pth", map_location=device)
    )

    model.eval()

    # ----------------------
    # INPUT
    # ----------------------
    with open(file_path, "r", encoding="utf-8") as f:
        html = f.read()

    input_indices = bpe.encode(html)
    input_tensor = torch.tensor([input_indices], dtype=torch.long).to(device)

    # ----------------------
    # USE SAME GENERATION AS TRAINING
    # ----------------------
    with torch.no_grad():
        pred_tokens = generate_sequence(
            model,
            input_tensor,
            sos_token,
            eos_token,
            max_len=max_len,
            device=device
        )

    result = bpe.decode(pred_tokens)

    print("\n===== TEST RESULT =====")
    print("Input:\n", html)
    print("\nOutput:\n", result)
    print("=======================\n")

    return result
     
if __name__ == "__main__":
    #TestPictures()
    
    #TestSequence("Patterns", "1,2,3,5,8")
    
    TestHTMLRemoval("HTML", "Test.html")