import random
import csv

# 1. Define our vocabulary configurations
SHAPES = ["sq", "cr", "rect", "tri", "line"]
SHAPE_NAMES_MAP = {
    "sq": ["square", "box"],
    "cr": ["circle", "ring"],
    "rect": ["rectangle", "rect"],
    "tri": ["triangle", "delta"],
    "line": ["line", "streak"]
}

DIRECTIONS = ["left", "right", "top", "bottom"]
RELATIONS = ["near", "beside", "next to", "close to"]


def inject_human_typos(text):
    """Introduces random typos, missing letters, and spacing issues into the text."""
    # Common geometric misspellings dictionary
    common_mistakes = {
        "triangle": ["triange", "triangel", "tringle", "trinagle","tirnagel","tirnalgel","tirnagle"],
        "rectangle": ["rectange", "rectangel", "rectangele", "rectanfle"],
        "square": ["sqare", "squar", "squr","sqr", "sq"],
        "circle": ["cirkle", "circl", "crcl", "cirecl"],
        "beside": ["bside", "beisde"],
        "near": ["ner", "naer"]
    }
    
    words = text.split()
    new_words = []
    
    for word in words:
        clean_word = word.lower().strip(".,!?")
        # 1. Swap with known common phonetic typos
        if clean_word in common_mistakes and random.random() < 0.25:
            new_words.append(random.choice(common_mistakes[clean_word]))
        # 2. Randomly drop a character (e.g., "first" -> "frst")
        elif len(word) > 4 and random.random() < 0.1:
            idx = random.randint(1, len(word) - 2)
            new_words.append(word[:idx] + word[idx+1:])
        # 3. Keep the correct word
        else:
            new_words.append(word)
            
    return " ".join(new_words)

def generate_random_state(num_shapes):
    """Generates a random canvas state string and its structured dictionary."""
    state_list = []
    state_strings = []
    
    for i in range(num_shapes):
        shape = random.choice(SHAPES)
        # Random canvas layout parameters (0 to 400 pixels)
        x = random.randint(10, 340)
        y = random.randint(10, 340)
        size = random.randint(20, 60)
        
        state_list.append({"type": shape, "x": x, "y": y, "size": size})
        state_strings.append(f"{shape}({x},{y},{size})")
        
    return state_list, " ".join(state_strings)

def create_variant():
    """Generates a single valid input-to-target spatial reasoning pair."""
    # Scale canvas context complexity randomly between 2 and 5 existing shapes
    num_shapes = random.randint(2, 5)
    state_list, state_str = generate_random_state(num_shapes)
    
    # Pick a random direction and relation modifier
    direction = random.choice(DIRECTIONS)
    relation = random.choice(RELATIONS)
    
    # Pick which shape class we want the user to target
    target_type = random.choice(SHAPES)
    target_word = random.choice(SHAPE_NAMES_MAP[target_type])
    
    # Filter out existing items matching the target type to compute spatial logic
    matching_shapes = [item for item in state_list if item["type"] == target_type]
    
    # Fallback if the randomized state didn't include our target type
    if not matching_shapes:
        target_type = state_list[0]["type"]
        target_word = random.choice(SHAPE_NAMES_MAP[target_type])
        matching_shapes = [state_list[0]]
        
    # Apply spatial math calculation (without hardcoding it in the final web runtime)
    if direction == "right":
        matching_shapes.sort(key=lambda s: s["x"], reverse=True)
    elif direction == "left":
        matching_shapes.sort(key=lambda s: s["x"])
    elif direction == "bottom":
        matching_shapes.sort(key=lambda s: s["y"], reverse=True)
    elif direction == "top":
        matching_shapes.sort(key=lambda s: s["y"])
        
    target_obj = matching_shapes[0] # This is the target object the AI must discover
    
    # Determine new shape deployment characteristics
    new_shape = random.choice(SHAPES)
    new_shape_name = random.choice(SHAPE_NAMES_MAP[new_shape])
    new_size = random.randint(30, 50)
    padding = random.randint(10, 25)
    
    # Calculate target spatial destination coordinates
    if direction == "right":
        new_x = target_obj["x"] + target_obj["size"] + padding
        new_y = target_obj["y"]
    elif direction == "left":
        new_x = max(10, target_obj["x"] - new_size - padding)
        new_y = target_obj["y"]
    elif direction == "bottom":
        new_x = target_obj["x"]
        new_y = target_obj["y"] + target_obj["size"] + padding
    elif direction == "top":
        new_x = target_obj["x"]
        new_y = max(10, target_obj["y"] - new_size - padding)

    # Human-like prompt command variations
    cmd_templates = [
        f"add a {new_shape_name} {relation} the first {target_word} from the {direction} side",
        f"generate a {new_shape_name} {relation} the {direction}most {target_word}",
        f"create a {new_shape_name} and put it {relation} the first {target_word} from the {direction}"
    ]
    command = random.choice(cmd_templates)

    if random.random() < 0.30:
        command = inject_human_typos(command)
    
    # Format tokens to map cleanly into your Seq2Seq Transformer input/output configurations
    input_prompt = f"state: {state_str} cmd: {command}"
    target_output = f"{state_str} {new_shape}({new_x},{new_y},{new_size})"
    
    return input_prompt, target_output

# 2. Build and export 30,000 structural combinations
TOTAL_VARIANTS = 50000
output_filename = "spatial_drawing_dataset_30k.csv"

print(f"Generating {TOTAL_VARIANTS} spatial reasoning records...")

with open(output_filename, mode='w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(["input_text", "target_text"]) # Header
    
    # Track unique rows to prevent accidental duplicate entries
    seen_inputs = set()
    generated = 0
    
    while generated < TOTAL_VARIANTS:
        inp, out = create_variant()
        if inp not in seen_inputs:
            seen_inputs.add(inp)
            writer.writerow([inp, out])
            generated += 1

print(f"Success! Saved dataset to {output_filename}")