from google import genai
from google.genai import types
import base64

class VertexAIClient:
    """Client class for interacting with Vertex AI custom models."""
    
    def __init__(self, project_id="841001393080", location="us-central1"):
        """Initialize the Vertex AI client.
        
        Args:
            project_id: Google Cloud project ID
            location: Google Cloud region
        """
        self.project_id = project_id
        self.location = location
        self.client = self._initialize_client()
        
    def _initialize_client(self):
        """Initialize the Vertex AI client.
        
        Returns:
            genai.Client: Initialized Vertex AI client
        """
        try:
            client = genai.Client(
                vertexai=True,
                project=self.project_id,
                location=self.location,
                http_options=types.HttpOptions(api_version='v1')
            )
            return client
        except Exception as e:
            print(f"Failed to initialize Vertex AI client: {e}")
            return None
    
    def generate_content(self, prompt_text, model_endpoint=None, stream=False, 
                         temperature=1.0, top_p=0.95, max_output_tokens=8192):
        """Generate content using the Vertex AI model.
        
        Args:
            prompt_text: Text prompt to send to the model
            model_endpoint: Model endpoint ID or name (default: custom endpoint)
            stream: Whether to stream the response
            temperature: Temperature for generation
            top_p: Top-p parameter for generation
            max_output_tokens: Maximum number of tokens to generate
            
        Returns:
            Response from the model
        """
        if not self.client:
            return "Failed to initialize Vertex AI client"
            
        if not model_endpoint:
            # Default to the custom model endpoint
            model_endpoint = f"projects/{self.project_id}/locations/{self.location}/endpoints/5894434557507141632"
        
        # Create content with user prompt
        contents = [{
            "role": "user",
            "parts": [{"text": prompt_text}]
        }]
        
        # Configure generation parameters
        generate_content_config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_HATE_SPEECH",
                    threshold="OFF"
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="OFF"
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    threshold="OFF"
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_HARASSMENT",
                    threshold="OFF"
                )
            ],
        )
        
        try:
            if stream:
                return self.stream_content(model_endpoint, contents, generate_content_config)
            else:
                response = self.client.generate_content(
                    model=model_endpoint,
                    contents=contents,
                    generation_config=generate_content_config
                )
                
                # Return the text response
                if hasattr(response, 'text'):
                    return response.text
                elif hasattr(response, 'candidates') and response.candidates:
                    return response.candidates[0].content.parts[0].text
                else:
                    return str(response)
                    
        except Exception as e:
            return f"Error generating content: {e}"
    
    def stream_content(self, model_endpoint, contents, config):
        """Stream content from the model.
        
        Args:
            model_endpoint: Model endpoint to use
            contents: Content to send to the model
            config: Generation config
            
        Returns:
            Generator that yields response chunks
        """
        try:
            for chunk in self.client.generate_content_stream(
                model=model_endpoint,
                contents=contents,
                generation_config=config,
            ):
                yield chunk.text
        except Exception as e:
            yield f"Error streaming content: {e}"


# Example usage
if __name__ == "__main__":
    client = VertexAIClient()
    
    # Example for non-streaming response
    response = client.generate_content("Tell me about proxy means testing for social welfare programs")
    print(response)
    
    # Example for streaming response
    print("\nStreaming response:")
    for chunk in client.generate_content("Tell me about proxy means testing for social welfare programs", 
                                         stream=True):
        print(chunk, end="")
