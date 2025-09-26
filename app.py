import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configuration
MODEL_NAME = "microsoft/TRELLIS-image-large"
DEFAULT_MAX_LENGTH = 512
DEFAULT_TEMPERATURE = 0.7

class TrellisModel:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
    
    def load_model(self):
        """Load the Trellis model and tokenizer"""
        try:
            logger.info("Loading Trellis tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODEL_NAME,
                trust_remote_code=True
            )
            
            logger.info("Loading Trellis model...")
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
                trust_remote_code=True
            )
            
            # Add pad token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("Model loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False
    
    def generate_text(self, prompt, max_length, temperature, top_p, top_k):
        """Generate text using the Trellis model"""
        if not self.model or not self.tokenizer:
            return "Error: Model not loaded properly"
        
        try:
            # Tokenize input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            
            # Generate text
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1
                )
            
            # Decode and return generated text
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return generated_text
            
        except Exception as e:
            logger.error(f"Error generating text: {str(e)}")
            return f"Error during text generation: {str(e)}"

# Initialize model
trellis_model = TrellisModel()

def generate_response(prompt, max_length, temperature, top_p, top_k):
    """Gradio interface function for text generation"""
    return trellis_model.generate_text(prompt, max_length, temperature, top_p, top_k)

def create_interface():
    """Create the Gradio interface"""
    
    # Load model when the interface is created
    if not trellis_model.load_model():
        raise RuntimeError("Failed to load the Trellis model")
    
    with gr.Blocks(theme=gr.themes.Soft(), title="Microsoft Trellis Demo") as demo:
        gr.Markdown("""
        # Microsoft Trellis Demo
        Interactive interface for Microsoft's Trellis model from Hugging Face
        """)
        
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(
                    label="Input Prompt",
                    placeholder="Enter your text here...",
                    lines=5,
                    max_lines=10
                )
                
                with gr.Accordion("Generation Parameters", open=False):
                    max_length = gr.Slider(
                        minimum=50,
                        maximum=2048,
                        value=DEFAULT_MAX_LENGTH,
                        step=50,
                        label="Max Length"
                    )
                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=DEFAULT_TEMPERATURE,
                        step=0.1,
                        label="Temperature"
                    )
                    top_p = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.9,
                        step=0.05,
                        label="Top-p (nucleus sampling)"
                    )
                    top_k = gr.Slider(
                        minimum=1,
                        maximum=100,
                        value=50,
                        step=1,
                        label="Top-k"
                    )
                
                generate_btn = gr.Button("Generate", variant="primary")
                
            with gr.Column():
                output = gr.Textbox(
                    label="Generated Text",
                    lines=10,
                    max_lines=15,
                    show_copy_button=True
                )
        
        # Examples
        gr.Examples(
            examples=[
                "Explain the concept of machine learning in simple terms:",
                "Write a short story about a robot learning to paint:",
                "What are the benefits of renewable energy?",
                "Create a recipe for chocolate chip cookies:"
            ],
            inputs=prompt
        )
        
        # Connect the button
        generate_btn.click(
            fn=generate_response,
            inputs=[prompt, max_length, temperature, top_p, top_k],
            outputs=output
        )
        
        # Also generate on Enter key
        prompt.submit(
            fn=generate_response,
            inputs=[prompt, max_length, temperature, top_p, top_k],
            outputs=output
        )
    
    return demo

if __name__ == "__main__":
    # Create and launch the interface
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True
    )