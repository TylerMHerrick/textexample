##### Imports #####
from tqdm import tqdm
import numpy as np

##### Data #####
data = """To be, or not to be, that is the question: Whether \
'tis nobler in the mind to suffer The slings and arrows of ou\
trageous fortune, Or to take arms against a sea of troubles A\
nd by opposing end them. To die—to sleep, No more; and by a s\
leep to say we end The heart-ache and the thousand natural sh\
ocks That flesh is heir to: 'tis a consummation Devoutly to b\
e wish'd. To die, to sleep; To sleep, perchance to dream—ay, \
there's the rub: For in that sleep of death what dreams may c\
ome, When we have shuffled off this mortal coil, Must give us\
 pause—there's the respect That makes calamity of so long lif\
e. For who would bear the whips and scorns of time, Th'oppres\
or's wrong, the proud man's contumely, The pangs of dispriz'\
d love, the law's delay, The insolence of office, and the spu\
rns That patient merit of th'unworthy takes, When he himself \
might his quietus make""".lower()

chars = sorted(set(data))  # Sort for consistent ordering
data_size, char_size = len(data), len(chars)
print(f'Data size: {data_size}, Char Size: {char_size}')

char_to_idx = {c:i for i, c in enumerate(chars)}
idx_to_char = {i:c for i, c in enumerate(chars)}

train_X, train_y = data[:-1], data[1:]

##### Helper Functions #####
def oneHotEncode(text):
    output = np.zeros((char_size, 1))
    output[char_to_idx[text]] = 1
    return output

# Xavier Normalized Initialization
def initWeights(input_size, output_size):
    return np.random.uniform(-1, 1, (output_size, input_size)) * np.sqrt(6 / (input_size + output_size))

##### Activation Functions #####
def sigmoid(input, derivative=False):
    if derivative:
        return input * (1 - input)
    return 1 / (1 + np.exp(-input))

def tanh(input, derivative=False):
    if derivative:
        return 1 - input ** 2
    return np.tanh(input)

def softmax(input):
    exp = np.exp(input - np.max(input))  # Stability improvement
    return exp / np.sum(exp)

def print_array(name, arr, sample_size=3):
    print(f"  {name}: shape {arr.shape}")
    flat = arr.flatten()
    sample = ", ".join([f"{x:.6f}" for x in flat[:sample_size]])
    if len(flat) > sample_size:
        sample += ", ..."
    print(f"    Values: [{sample}]")

def print_matrix(name, matrix, sample_rows=2, sample_cols=3):
    print(f"  {name}: shape {matrix.shape}")
    rows = min(sample_rows, matrix.shape[0])
    for i in range(rows):
        row = matrix[i]
        sample = ", ".join([f"{x:.6f}" for x in row[:sample_cols]])
        if matrix.shape[1] > sample_cols:
            sample += ", ..."
        print(f"    Row {i}: [{sample}]")
    if matrix.shape[0] > sample_rows:
        print(f"    ... {matrix.shape[0] - sample_rows} more rows ...")

##### Long Short-Term Memory Network Class #####
class LSTM:
    def __init__(self, input_size, hidden_size, output_size, num_epochs, learning_rate):
        # Hyperparameters
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.num_epochs = num_epochs
        
        # Print initialization details
        print("\n" + "="*80)
        print("LSTM INITIALIZATION")
        print("="*80)
        print(f"Input size: {input_size}, Hidden size: {hidden_size}, Output size: {output_size}")
        print(f"Epochs: {num_epochs}, Learning rate: {learning_rate}")
        
        # Forget Gate
        self.wf = initWeights(input_size, hidden_size)
        self.bf = np.zeros((hidden_size, 1))
        print_matrix("Forget Gate Weights (Wf)", self.wf)
        print_array("Forget Gate Biases (bf)", self.bf)

        # Input Gate
        self.wi = initWeights(input_size, hidden_size)
        self.bi = np.zeros((hidden_size, 1))
        print_matrix("Input Gate Weights (Wi)", self.wi)
        print_array("Input Gate Biases (bi)", self.bi)

        # Candidate Gate
        self.wc = initWeights(input_size, hidden_size)
        self.bc = np.zeros((hidden_size, 1))
        print_matrix("Candidate Gate Weights (Wc)", self.wc)
        print_array("Candidate Gate Biases (bc)", self.bc)

        # Output Gate
        self.wo = initWeights(input_size, hidden_size)
        self.bo = np.zeros((hidden_size, 1))
        print_matrix("Output Gate Weights (Wo)", self.wo)
        print_array("Output Gate Biases (bo)", self.bo)

        # Final Gate
        self.wy = initWeights(hidden_size, output_size)
        self.by = np.zeros((output_size, 1))
        print_matrix("Output Weights (Wy)", self.wy)
        print_array("Output Biases (by)", self.by)
        
        # Debug tracking
        self.debug_mode = True

    # Reset Network Memory
    def reset(self):
        self.concat_inputs = {}
        self.hidden_states = {-1: np.zeros((self.hidden_size, 1))}
        self.cell_states = {-1: np.zeros((self.hidden_size, 1))}
        self.candidate_gates = {}
        self.output_gates = {}
        self.forget_gates = {}
        self.input_gates = {}
        self.outputs = {}
        
        # Print initialization
        if self.debug_mode:
            print("\n" + "="*80)
            print("RESETTING LSTM MEMORY")
            print("="*80)
            print("Initial hidden state (h_{-1}):")
            print_array("h_{-1}", self.hidden_states[-1])
            print("Initial cell state (c_{-1}):")
            print_array("c_{-1}", self.cell_states[-1])

    # Forward Propagation
    def forward(self, inputs):
        self.reset()
        outputs = []
        
        for q in range(len(inputs)):
            # Get current character
            current_char = idx_to_char[np.argmax(inputs[q])]
            
            # Print step header
            if self.debug_mode:
                print("\n" + "="*80)
                print(f"FORWARD PASS - TIME STEP {q}")
                print("="*80)
                print(f"Processing character: '{current_char}'")
            
            # 1. Concatenate previous hidden state with current input
            self.concat_inputs[q] = np.concatenate((self.hidden_states[q - 1], inputs[q]))
            if self.debug_mode:
                print("\n1. CONCATENATE [h_{t-1}, x_t]:")
                print(f"  h_{{t-1}} shape: {self.hidden_states[q-1].shape}")
                print(f"  x_t shape: {inputs[q].shape}")
                print(f"  Concatenated shape: {self.concat_inputs[q].shape}")
                print_array("Concatenated vector", self.concat_inputs[q])
            
            # 2. Forget Gate
            forget_gate_input = np.dot(self.wf, self.concat_inputs[q]) + self.bf
            self.forget_gates[q] = sigmoid(forget_gate_input)
            if self.debug_mode:
                print("\n2. FORGET GATE:")
                print("  f_t = sigmoid(Wf · [h_{t-1}, x_t] + bf)")
                print_array("Forget gate input (Wf·[h,x] + bf)", forget_gate_input)
                print_array("Forget gate output (f_t)", self.forget_gates[q])
            
            # 3. Input Gate
            input_gate_input = np.dot(self.wi, self.concat_inputs[q]) + self.bi
            self.input_gates[q] = sigmoid(input_gate_input)
            if self.debug_mode:
                print("\n3. INPUT GATE:")
                print("  i_t = sigmoid(Wi · [h_{t-1}, x_t] + bi)")
                print_array("Input gate input (Wi·[h,x] + bi)", input_gate_input)
                print_array("Input gate output (i_t)", self.input_gates[q])
            
            # 4. Candidate Gate
            candidate_gate_input = np.dot(self.wc, self.concat_inputs[q]) + self.bc
            self.candidate_gates[q] = tanh(candidate_gate_input)
            if self.debug_mode:
                print("\n4. CANDIDATE GATE:")
                print("  č_t = tanh(Wc · [h_{t-1}, x_t] + bc)")
                print_array("Candidate gate input (Wc·[h,x] + bc)", candidate_gate_input)
                print_array("Candidate value (č_t)", self.candidate_gates[q])
            
            # 5. Cell State Update
            self.cell_states[q] = (self.forget_gates[q] * self.cell_states[q - 1] + 
                                  self.input_gates[q] * self.candidate_gates[q])
            if self.debug_mode:
                print("\n5. CELL STATE UPDATE:")
                print("  c_t = f_t * c_{t-1} + i_t * č_t")
                print_array("f_t * c_{t-1}", self.forget_gates[q] * self.cell_states[q - 1])
                print_array("i_t * č_t", self.input_gates[q] * self.candidate_gates[q])
                print_array("New cell state (c_t)", self.cell_states[q])
            
            # 6. Output Gate
            output_gate_input = np.dot(self.wo, self.concat_inputs[q]) + self.bo
            self.output_gates[q] = sigmoid(output_gate_input)
            if self.debug_mode:
                print("\n6. OUTPUT GATE:")
                print("  o_t = sigmoid(Wo · [h_{t-1}, x_t] + bo)")
                print_array("Output gate input (Wo·[h,x] + bo)", output_gate_input)
                print_array("Output gate (o_t)", self.output_gates[q])
            
            # 7. Hidden State Update
            tanh_cell = tanh(self.cell_states[q])
            self.hidden_states[q] = self.output_gates[q] * tanh_cell
            if self.debug_mode:
                print("\n7. HIDDEN STATE UPDATE:")
                print("  h_t = o_t * tanh(c_t)")
                print_array("tanh(c_t)", tanh_cell)
                print_array("New hidden state (h_t)", self.hidden_states[q])
            
            # 8. Output Prediction
            output = np.dot(self.wy, self.hidden_states[q]) + self.by
            outputs.append(output)
            self.outputs[q] = output
            
            if self.debug_mode:
                print("\n8. OUTPUT PREDICTION:")
                print("  y_t = Wy · h_t + by")
                print_array("Output logits (y_t)", output)
                
                # Prediction analysis
                probs = softmax(output)
                pred_idx = np.argmax(probs)
                pred_char = idx_to_char[pred_idx]
                actual_next = train_y[q] if q < len(train_y) else 'END'
                
                print(f"  Probabilities (top 5):")
                top_idxs = np.argsort(probs.flatten())[-5:][::-1]
                for i in top_idxs:
                    print(f"    '{idx_to_char[i]}': {probs[i][0]:.4f}")
                print(f"  Predicted next: '{pred_char}' (Actual next: '{actual_next}')")
        
        return outputs

    # Backward Propagation
    def backward(self, errors, inputs):
        if self.debug_mode:
            print("\n" + "="*80)
            print("BACKWARD PASS")
            print("="*80)
            print("Starting backpropagation through time...")
        
        # Initialize gradients
        d_wf = np.zeros_like(self.wf)
        d_bf = np.zeros_like(self.bf)
        d_wi = np.zeros_like(self.wi)
        d_bi = np.zeros_like(self.bi)
        d_wc = np.zeros_like(self.wc)
        d_bc = np.zeros_like(self.bc)
        d_wo = np.zeros_like(self.wo)
        d_bo = np.zeros_like(self.bo)
        d_wy = np.zeros_like(self.wy)
        d_by = np.zeros_like(self.by)
        
        # Initialize gradients for next time step
        dh_next = np.zeros_like(self.hidden_states[0])
        dc_next = np.zeros_like(self.cell_states[0])
        
        # Backward pass through time
        for q in reversed(range(len(inputs))):
            if self.debug_mode:
                print("\n" + "="*60)
                print(f"BACKWARD PASS - TIME STEP {q}")
                print("="*60)
                current_char = idx_to_char[np.argmax(inputs[q][self.hidden_size:])]
                actual_next = train_y[q] if q < len(train_y) else 'END'
                print(f"Processing time step {q} (Character: '{current_char}', Actual next: '{actual_next}')")
            
            error = errors[q]
            if self.debug_mode:
                print("\n1. ERROR AT OUTPUT:")
                print_array("Error (dL/dy)", error)
            
            # 2. Final gate gradients
            if self.debug_mode:
                print("\n2. FINAL GATE GRADIENTS:")
                print("  dWy += error · h_t^T")
                print("  d_by += error")
            
            d_wy += np.dot(error, self.hidden_states[q].T)
            d_by += error
            
            if self.debug_mode:
                print_array("dWy (increment)", np.dot(error, self.hidden_states[q].T))
                print_array("d_by (increment)", error)
            
            # 3. Hidden state gradient
            dh = np.dot(self.wy.T, error) + dh_next
            if self.debug_mode:
                print("\n3. HIDDEN STATE GRADIENT:")
                print("  dh = Wy^T · error + dh_next")
                print_array("dh", dh)
            
            # 4. Output gate gradients
            tanh_ct = tanh(self.cell_states[q])
            d_o = dh * tanh_ct * sigmoid(self.output_gates[q], derivative=True)
            if self.debug_mode:
                print("\n4. OUTPUT GATE GRADIENTS:")
                print("  do = dh * tanh(c_t) * sigmoid'(o_t)")
                print_array("do", d_o)
            
            d_wo += np.dot(d_o, inputs[q].T)
            d_bo += d_o
            if self.debug_mode:
                print_array("dWo (increment)", np.dot(d_o, inputs[q].T))
                print_array("dbo (increment)", d_o)
            
            # 5. Cell state gradient
            dc = dh * self.output_gates[q] * tanh(tanh_ct, derivative=True) + dc_next
            if self.debug_mode:
                print("\n5. CELL STATE GRADIENT:")
                print("  dc = dh * o_t * tanh'(tanh(c_t)) + dc_next")
                print_array("dc", dc)
            
            # 6. Forget gate gradients
            d_f = dc * self.cell_states[q-1] * sigmoid(self.forget_gates[q], derivative=True)
            if self.debug_mode:
                print("\n6. FORGET GATE GRADIENTS:")
                print("  df = dc * c_{t-1} * sigmoid'(f_t)")
                print_array("df", d_f)
            
            d_wf += np.dot(d_f, inputs[q].T)
            d_bf += d_f
            if self.debug_mode:
                print_array("dWf (increment)", np.dot(d_f, inputs[q].T))
                print_array("dbf (increment)", d_f)
            
            # 7. Input gate gradients
            d_i = dc * self.candidate_gates[q] * sigmoid(self.input_gates[q], derivative=True)
            if self.debug_mode:
                print("\n7. INPUT GATE GRADIENTS:")
                print("  di = dc * č_t * sigmoid'(i_t)")
                print_array("di", d_i)
            
            d_wi += np.dot(d_i, inputs[q].T)
            d_bi += d_i
            if self.debug_mode:
                print_array("dWi (increment)", np.dot(d_i, inputs[q].T))
                print_array("dbi (increment)", d_i)
            
            # 8. Candidate gate gradients
            d_c = dc * self.input_gates[q] * tanh(self.candidate_gates[q], derivative=True)
            if self.debug_mode:
                print("\n8. CANDIDATE GATE GRADIENTS:")
                print("  dc = dc * i_t * tanh'(č_t)")
                print_array("dc (candidate)", d_c)
            
            d_wc += np.dot(d_c, inputs[q].T)
            d_bc += d_c
            if self.debug_mode:
                print_array("dWc (increment)", np.dot(d_c, inputs[q].T))
                print_array("dbc (increment)", d_c)
            
            # 9. Concatenated input gradient
            d_z = (np.dot(self.wf.T, d_f) + 
                  np.dot(self.wi.T, d_i) + 
                  np.dot(self.wc.T, d_c) + 
                  np.dot(self.wo.T, d_o))
            if self.debug_mode:
                print("\n9. CONCATENATED INPUT GRADIENT:")
                print("  dz = Wf^T·df + Wi^T·di + Wc^T·dc + Wo^T·do")
                print_array("dz", d_z)
            
            # 10. Split gradient for next time step
            dh_next = d_z[:self.hidden_size, :]
            dc_next = self.forget_gates[q] * dc
            if self.debug_mode:
                print("\n10. PROPAGATE TO PREVIOUS TIME STEP:")
                print("  dh_next = dz[:hidden_size]")
                print("  dc_next = f_t * dc")
                print_array("dh_next", dh_next)
                print_array("dc_next", dc_next)
        
        # Clip gradients to prevent explosion
        for d in [d_wf, d_bf, d_wi, d_bi, d_wc, d_bc, d_wo, d_bo, d_wy, d_by]:
            np.clip(d, -1, 1, out=d)
        
        # Update weights
        self.wf += d_wf * self.learning_rate
        self.bf += d_bf * self.learning_rate
        self.wi += d_wi * self.learning_rate
        self.bi += d_bi * self.learning_rate
        self.wc += d_wc * self.learning_rate
        self.bc += d_bc * self.learning_rate
        self.wo += d_wo * self.learning_rate
        self.bo += d_bo * self.learning_rate
        self.wy += d_wy * self.learning_rate
        self.by += d_by * self.learning_rate
        
        if self.debug_mode:
            print("\n" + "="*80)
            print("WEIGHT UPDATES")
            print("="*80)
            print("Updated weights with learning rate =", self.learning_rate)
            print_matrix("Updated Wf", self.wf)
            print_matrix("Updated Wi", self.wi)
            print_matrix("Updated Wc", self.wc)
            print_matrix("Updated Wo", self.wo)
            print_matrix("Updated Wy", self.wy)

    # Train
    def train(self, inputs, labels):
        inputs = [oneHotEncode(input) for input in inputs]
        
        for epoch in range(self.num_epochs):
            print("\n" + "="*80)
            print(f"STARTING EPOCH {epoch+1}/{self.num_epochs}")
            print("="*80)
            
            # Only debug first epoch
            self.debug_mode = (epoch == 0)
            
            # Forward pass
            predictions = self.forward(inputs)
            
            # Calculate errors
            errors = []
            for q in range(len(predictions)):
                # Softmax gradient: dL/dz = p - y
                probs = softmax(predictions[q])
                error = probs.copy()
                error[char_to_idx[labels[q]]] -= 1
                errors.append(error)
            
            # Backward pass
            self.backward(errors, self.concat_inputs)
            
            # Turn off debug after first epoch
            if epoch == 0:
                self.debug_mode = False
                
            # Calculate loss for progress
            loss = 0
            for q in range(len(predictions)):
                probs = softmax(predictions[q])
                loss += -np.log(probs[char_to_idx[labels[q]]])
            loss /= len(predictions)
            print(f"Epoch {epoch+1} Loss: {loss[0]:.4f}")
    
    # Test
    def test(self, inputs, labels):
        print("\n" + "="*80)
        print("TESTING MODEL")
        print("="*80)
        
        accuracy = 0
        inputs = [oneHotEncode(input) for input in inputs]
        probabilities = self.forward(inputs)

        output = ''
        for q in range(len(labels)):
            probs = softmax(probabilities[q].reshape(-1))
            prediction_idx = np.argmax(probs)
            prediction = idx_to_char[prediction_idx]
            output += prediction

            if prediction == labels[q]:
                accuracy += 1

        print(f'Ground Truth:\n{labels}\n')
        print(f'Predictions:\n{output}\n')
        print(f'Accuracy: {round(accuracy * 100 / len(inputs), 2)}%')


# Initialize Network with smaller size for readability
print("\n" + "="*80)
print("INITIALIZING NETWORK")
print("="*80)
hidden_size = 10
lstm = LSTM(input_size=char_size + hidden_size, 
            hidden_size=hidden_size, 
            output_size=char_size, 
            num_epochs=5,  # Reduced for demonstration
            learning_rate=0.05)

##### Training #####
lstm.train(train_X, train_y)

##### Testing #####
lstm.test(train_X, train_y)