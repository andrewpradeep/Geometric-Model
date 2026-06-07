# Geometric Model

This a customized model created and trained for converting user command on creating shapes into canvas api commands in the CreamBoard

Model - t5-efficient-tiny (google)

Optimized as a in-browser model running on ONNX runtime should be under 50mb after training and Quantization

# CreamBoard

CreamBoard is a lazy attempt to create a whiteBoards/Excalidraw replica built from the scratch while learning the canvas api and collision detection techniques

# Shapes

Shapes are canvas elements created with the generic shapes like Square, Circle, rectangle

# Current Implementation

I am currently training this model on 

1. Generic shapes
2. Fault tolerance for user mistakes on commands

this is done using a encoder-decoder architecture 

Model takes user text as inputs and create a vector output from the encoder

Decoder takes the vector as input and generates command for the canvas api to generate shapes



# Future Roadmaps

The future roadmap is to include `doodles`

I am thinking about using google's `Sketch-RNN` to create doodle's in canvas 

Constraints 

1. It should be under 50mb( hopefully under 35mb) so that user does not feel the latency too much of downloading the model
2. It should create all objects not only limited to animals/cars or a specific category
3. It should be fault tolerant to user's commands ( we make typing mistakes and doodles are used by kids so the fault tolerance is non-negotiable)


# How it Works

1. Create a environement so it is isolated from your global run time
2. Install dependencies

```pip install -r requirements.txt```

3. Create data sets for training 

```python3 ./src/data_generator.py```

4. Start Training and Quantization

```python3 ./src/main.py```


we use a `Synthetic Data Generator Script` to generate data set with some randomness and I have added a inject_human_typos method to create mistakes in commands




