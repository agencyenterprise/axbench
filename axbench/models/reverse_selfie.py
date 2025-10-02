from .model import Model
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import os
import pandas as pd
from pyvene import (
    IntervenableConfig,
    IntervenableModel
)
from .interventions import AdditionIntervention, SubspaceIntervention
from ..utils.model_utils import gather_residual_activations
from transformers import set_seed

import logging
logging.basicConfig(format='%(asctime)s,%(msecs)03d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s',
    datefmt='%Y-%m-%d:%H:%M:%S',
    level=logging.WARN)
logger = logging.getLogger(__name__)


class ReverseSelfIE(Model):
    """
    Reverse SelfIE: Optimize steering vectors to match concept descriptions
    
    Given a natural language concept description, this method optimizes a steering vector
    such that when injected into the model, it generates that description (minimizing SelfIE loss).
    The optimized vector is then used for activation steering.
    """
    
    def __init__(self, model, tokenizer, layer, training_args=None, **kwargs):
        # Initialize base Model attributes
        super().__init__(model, tokenizer, layer, training_args, **kwargs)
        
        # Initialize trained_bias (will be loaded if use_bias=True)
        # For now, set to zeros - will be loaded from file later if needed
        self.trained_bias = torch.zeros(model.config.hidden_size, device=self.device)
    
    def __str__(self):
        return 'ReverseSelfIE'
    
    def make_model(self, **kwargs):
        mode = kwargs.get("mode", "latent")
        intervention_type = kwargs.get("intervention_type", "addition")
        
        if mode == "steering":
            if intervention_type == "addition":
                ax = AdditionIntervention(
                    embed_dim=self.model.config.hidden_size, 
                    low_rank_dimension=kwargs.get("low_rank_dimension", 1),
                )
            elif intervention_type == "clamping":
                ax = SubspaceIntervention(
                    embed_dim=self.model.config.hidden_size, 
                    low_rank_dimension=kwargs.get("low_rank_dimension", 1),
                )
            else:
                raise ValueError(f"Intervention type {intervention_type} not supported")
        else:
            # For latent mode, use AdditionIntervention
            ax = AdditionIntervention(
                embed_dim=self.model.config.hidden_size, 
                low_rank_dimension=kwargs.get("low_rank_dimension", 1),
            )
        
        layers = self.steering_layers if self.steering_layers else [self.layer]
        self.ax = ax.to(self.device)
        self.ax.train()
        
        ax_config = IntervenableConfig(representations=[{
            "layer": l,
            "component": f"model.layers[{l}].output",
            "low_rank_dimension": kwargs.get("low_rank_dimension", 1),
            "intervention": self.ax
        } for l in layers])
        
        ax_model = IntervenableModel(ax_config, self.model)
        ax_model.set_device(self.device)
        self.ax_model = ax_model
        
        # Store Reverse SelfIE specific parameters
        # Try to get from kwargs first (passed from make_model), then from model_params
        model_params = kwargs.get("model_params", None)
        
        self.selfie_scale = kwargs.get("selfie_scale", 
                                       getattr(model_params, 'selfie_scale', 3.8) if model_params else 3.8)
        self.selfie_num_steps = kwargs.get("selfie_num_steps",
                                           getattr(model_params, 'selfie_num_steps', 500) if model_params else 500)
        self.selfie_learning_rate = kwargs.get("selfie_learning_rate",
                                               getattr(model_params, 'selfie_learning_rate', 0.01) if model_params else 0.01)
        self.selfie_constrain_unit_norm = kwargs.get("selfie_constrain_unit_norm",
                                                     getattr(model_params, 'selfie_constrain_unit_norm', True) if model_params else True)
        self.selfie_use_bias = kwargs.get("selfie_use_bias",
                                          getattr(model_params, 'selfie_use_bias', False) if model_params else False)
        
        # Load bias vector if specified
        selfie_bias_path = kwargs.get("selfie_bias_path",
                                      getattr(model_params, 'selfie_bias_path', None) if model_params else None)
        
        logger.warning(f"DEBUG make_model: selfie_use_bias={self.selfie_use_bias}, bias_path={selfie_bias_path}")
        
        if selfie_bias_path and os.path.exists(selfie_bias_path):
            loaded_bias = torch.load(selfie_bias_path, map_location=self.device)
            self.trained_bias = loaded_bias.to(self.device)
            logger.warning(f"✓ Loaded bias vector from {selfie_bias_path}, shape: {self.trained_bias.shape}, norm: {self.trained_bias.norm():.4f}")
        elif self.selfie_use_bias and not selfie_bias_path:
            logger.warning("⚠️  selfie_use_bias=True but no bias path provided, using zero bias")
        elif not self.selfie_use_bias:
            logger.warning("selfie_use_bias=False, not loading bias")
        
    def _get_selfie_prompt_template(self):
        """
        Get the SelfIE prompt template for Gemma models
        
        Uses <unk> tokens as injection points for the soft token embeddings
        """
        return (
            "<bos><start_of_turn>user\n"
            'What is the meaning of "<unk>"?<end_of_turn>\n'
            "<start_of_turn>model\n"
            'The meaning of "<unk>" is "'
        )
    
    @torch.no_grad()
    def _forward_selfie(self, vector: torch.Tensor, scale: float = 3.8, 
                       use_bias: bool = False, max_new_tokens: int = 50) -> str:
        """
        Run forward SelfIE: generate description from vector (greedy decoding)
        
        Args:
            vector: Input vector to describe
            scale: Scaling factor for the vector
            use_bias: Whether to add trained bias
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated text description
        """
        prompt = self._get_selfie_prompt_template()
        
        # Tokenize prompt
        prompt_tokens = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        
        # Find <unk> positions
        unk_token_id = self.tokenizer.unk_token_id
        unk_positions = (prompt_tokens['input_ids'][0] == unk_token_id).nonzero(as_tuple=True)[0].tolist()
        
        # Prepare vector for injection
        if vector.norm() < 1e-9:
            raise ValueError("Vector has zero norm")
        
        vector_normalized = vector / vector.norm()
        if use_bias:
            injection_vector = (scale * vector_normalized + self.trained_bias).to(self.model.dtype)
        else:
            injection_vector = (scale * vector_normalized).to(self.model.dtype)
        
        # Get embeddings and inject vector
        embeddings = self.model.model.embed_tokens(prompt_tokens['input_ids'])
        for pos in unk_positions:
            embeddings[:, pos] += injection_vector
        
        # Generate with greedy decoding
        outputs = self.model.generate(
            inputs_embeds=embeddings,
            attention_mask=prompt_tokens['attention_mask'],
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        # When using inputs_embeds, generate() returns ONLY the newly generated tokens
        # (not including the prompt), so we can decode directly
        description = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # Clean up - remove end tokens
        if '"<end_of_turn>' in description:
            description = description.split('"<end_of_turn>')[0]
        elif '<end_of_turn>' in description:
            description = description.split('<end_of_turn>')[0]
        elif '<eos>' in description:
            description = description.split('<eos>')[0]
        elif description.endswith('"'):
            description = description[:-1]
        
        return description.strip()
    
    def _optimize_vector_for_concept(
        self, 
        concept_text: str,
        vector_dim: int,
        num_steps: int = 500,
        learning_rate: float = 0.01,
        scale: float = 3.8,
        constrain_unit_norm: bool = True,
        use_bias: bool = False,
        log_interval: int = 100
    ) -> torch.Tensor:
        """
        Optimize a vector to produce the target concept description when injected
        
        Args:
            concept_text: Target concept description
            vector_dim: Dimension of vector (model hidden size)
            num_steps: Number of optimization steps
            learning_rate: Learning rate for AdamW
            scale: Scaling factor for vector
            constrain_unit_norm: Whether to constrain vector to unit norm
            log_interval: How often to log progress
            
        Returns:
            Optimized vector (not normalized if constrain_unit_norm=True, final version after constraints)
        """
        # Initialize vector in Float32 for optimizer
        vector = torch.zeros(vector_dim, device=self.device, dtype=torch.float32, requires_grad=True)
        
        # Setup optimizer
        optimizer = torch.optim.AdamW([vector], lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_steps, eta_min=learning_rate * 0.01
        )
        
        # Create target prompt
        prompt_template = self._get_selfie_prompt_template()
        full_target = prompt_template + concept_text
        
        # Tokenize with special tokens enabled to get <unk> token IDs
        prompt_tokens = self.tokenizer(prompt_template, return_tensors="pt", add_special_tokens=False).to(self.device)
        target_tokens = self.tokenizer(full_target, return_tensors="pt", add_special_tokens=False).to(self.device)
        prompt_length = prompt_tokens['input_ids'].shape[1]
        
        # Find positions of <unk> tokens in the prompt
        unk_token_id = self.tokenizer.unk_token_id
        unk_positions = (target_tokens['input_ids'][0] == unk_token_id).nonzero(as_tuple=True)[0].tolist()
        
        if len(unk_positions) < 2:
            raise ValueError(f"Expected 2 <unk> tokens in prompt, found {len(unk_positions)}")
        
        logger.warning(f"Optimizing vector for: '{concept_text[:50]}...'")
        logger.warning(f"Found <unk> tokens at positions: {unk_positions}")
        logger.warning(f"DEBUG: use_bias={use_bias}, trained_bias norm={self.trained_bias.norm():.6f}")
        
        for step in range(num_steps):
            optimizer.zero_grad()
            
            # Prepare vector for injection (convert to model dtype)
            if constrain_unit_norm:
                vector_normalized = vector / (vector.norm() + 1e-8)
                if use_bias:
                    # Add trained bias if available
                    injection_vector = (scale * vector_normalized + self.trained_bias).to(self.model.dtype)
                else:
                    injection_vector = (scale * vector_normalized).to(self.model.dtype)
            else:
                if use_bias:
                    injection_vector = (vector + self.trained_bias).to(self.model.dtype)
                else:
                    injection_vector = vector.to(self.model.dtype)
            
            # Debug first step
            if step == 0:
                vec_norm = vector.norm().item()
                inj_norm = injection_vector.norm().item()
                logger.warning(f"DEBUG Step 0: vector norm={vec_norm:.6f}, injection_vector norm={inj_norm:.6f}, bias_contribution={inj_norm - (scale * vec_norm / (vec_norm + 1e-8)):.6f}")
            
            # Forward pass: inject vector at <unk> token positions
            with torch.no_grad():
                embeddings = self.model.model.embed_tokens(target_tokens['input_ids'])
            
            # Inject the same vector at all <unk> positions
            embeddings_injected = embeddings.clone()
            for pos in unk_positions:
                embeddings_injected[:, pos] += injection_vector
            
            # Forward through model
            outputs = self.model(
                inputs_embeds=embeddings_injected,
                attention_mask=target_tokens['attention_mask'],
                use_cache=False
            )
            
            # Compute cross-entropy loss on target text after prompt
            logits = outputs.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = target_tokens['input_ids'][:, 1:].contiguous()
            
            # Only compute loss on tokens after the prompt
            if prompt_length > 0:
                loss = F.cross_entropy(
                    shift_logits[:, prompt_length-1:].reshape(-1, shift_logits.size(-1)),
                    shift_labels[:, prompt_length-1:].reshape(-1)
                )
            else:
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1)
                )
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            if (step + 1) % log_interval == 0:
                current_lr = scheduler.get_last_lr()[0]
                logger.warning(f"  Step {step+1}/{num_steps}: Loss = {loss.item():.6f}, LR = {current_lr:.2e}")
        
        # Return the final vector (after applying constraints if needed)
        with torch.no_grad():
            if constrain_unit_norm:
                final_vector = vector / (vector.norm() + 1e-8)
            else:
                final_vector = vector.clone()
        
        return final_vector.detach()
    
    def train(self, examples, **kwargs):
        """
        Train Reverse SelfIE by optimizing a vector for each concept
        
        Args:
            examples: Training data with concept descriptions
            **kwargs: Additional arguments (concept description in 'output_concept' column)
        """
        torch.cuda.empty_cache()
        set_seed(self.training_args.seed if hasattr(self.training_args, 'seed') else 42)
        
        # Extract concept description from training examples
        # The concept description is in the 'output_concept' column
        if "output_concept" in examples.columns:
            concept_text = examples["output_concept"].iloc[0]
        else:
            raise ValueError("No 'output_concept' column found in training data for Reverse SelfIE")
        
        logger.warning(f"Training Reverse SelfIE for concept: '{concept_text[:100]}...'")
        
        # Get Reverse SelfIE parameters from training_args if available
        selfie_num_steps = getattr(self.training_args, 'selfie_num_steps', self.selfie_num_steps)
        selfie_learning_rate = getattr(self.training_args, 'selfie_learning_rate', self.selfie_learning_rate)
        selfie_scale = getattr(self.training_args, 'selfie_scale', self.selfie_scale)
        selfie_constrain_unit_norm = getattr(self.training_args, 'selfie_constrain_unit_norm', self.selfie_constrain_unit_norm)
        selfie_use_bias = getattr(self.training_args, 'selfie_use_bias', self.selfie_use_bias)
        
        # Load bias if specified in training args and not already loaded
        selfie_bias_path = getattr(self.training_args, 'selfie_bias_path', None)
        if selfie_bias_path and os.path.exists(selfie_bias_path):
            if self.trained_bias.norm() < 1e-6:  # Only load if current bias is ~zero
                loaded_bias = torch.load(selfie_bias_path, map_location=self.device)
                self.trained_bias = loaded_bias.to(self.device)
                logger.warning(f"✓ Loaded bias from training_args: {selfie_bias_path}, norm: {self.trained_bias.norm():.4f}")
        
        # DEBUGGING: Print bias usage info
        logger.warning("="*80)
        logger.warning("REVERSE SELFIE CONFIGURATION:")
        logger.warning("="*80)
        logger.warning(f"  selfie_use_bias: {selfie_use_bias}")
        logger.warning(f"  selfie_bias_path: {selfie_bias_path}")
        logger.warning(f"  trained_bias norm: {self.trained_bias.norm():.6f}")
        logger.warning(f"  trained_bias device: {self.trained_bias.device}")
        logger.warning(f"  selfie_scale: {selfie_scale}")
        logger.warning(f"  constrain_unit_norm: {selfie_constrain_unit_norm}")
        logger.warning(f"  num_steps: {selfie_num_steps}")
        logger.warning("="*80)
        
        # Optimize vector
        optimized_vector = self._optimize_vector_for_concept(
            concept_text=concept_text,
            vector_dim=self.model.config.hidden_size,
            num_steps=selfie_num_steps,
            learning_rate=selfie_learning_rate,
            scale=selfie_scale,
            constrain_unit_norm=selfie_constrain_unit_norm,
            use_bias=selfie_use_bias,
            log_interval=100
        )
        
        # Store the optimized vector in the intervention
        # The vector is stored in the AdditionIntervention's 'proj.weight' parameter
        # For AdditionIntervention: weight shape is [low_rank_dim, embed_dim]
        # We have low_rank_dimension=1, so weight shape is [1, embed_dim]
        # 
        # IMPORTANT: Store the UNIT vector (not scaled)
        # The scaling will be controlled by the 'factor' parameter during steering
        # This allows us to independently control SelfIE scale (for optimization) 
        # and steering strength (for inference)
        self.ax.proj.weight.data = optimized_vector.unsqueeze(0)  # Already unit norm if constrain_unit_norm=True
        
        # Set bias to zero
        self.ax.proj.bias.data = torch.zeros_like(self.ax.proj.bias.data)
        
        # SANITY CHECK: Run forward SelfIE on the optimized vector
        logger.warning("="*80)
        logger.warning("SANITY CHECK: Running forward SelfIE on optimized vector...")
        logger.warning("="*80)
        generated_description = self._forward_selfie(
            optimized_vector, 
            scale=selfie_scale, 
            use_bias=selfie_use_bias,
            max_new_tokens=50
        )
        logger.warning(f"Original concept: '{concept_text}'")
        logger.warning(f"Generated from optimized vector: '{generated_description}'")
        logger.warning("="*80)
        
        logger.warning("Reverse SelfIE training finished.")
    
    @torch.no_grad()
    def predict_latent(self, examples, **kwargs):
        """
        Predict latent activations by measuring vector activation strength
        Similar to other steering vector methods
        """
        self.ax.eval()
        batch_size = kwargs.get('batch_size', 32)
        prefix_length = kwargs.get('prefix_length', 1)
        
        all_max_act = []
        
        # Process in batches
        for i in range(0, len(examples), batch_size):
            batch = examples.iloc[i:i + batch_size]
            inputs = self.tokenizer(
                batch["input"].tolist(), return_tensors="pt", 
                add_special_tokens=True, padding=True, truncation=True
            ).to(self.device)
            
            # Get activations at the target layer
            activations = gather_residual_activations(
                self.model, self.layer, inputs
            ).detach()
            
            # Compute dot product with steering vector
            # ax.proj.weight shape: [1, embed_dim]
            steering_vec = self.ax.proj.weight.squeeze(0)  # [embed_dim]
            
            # Compute activation for each sequence
            seq_lens = inputs["attention_mask"].sum(dim=1) - prefix_length
            for seq_idx in range(len(batch)):
                seq_acts = activations[seq_idx, prefix_length:prefix_length + seq_lens[seq_idx]]
                # Dot product with steering vector
                projections = torch.matmul(seq_acts, steering_vec)
                max_act = projections.max().item()
                all_max_act.append(max_act)
        
        return {
            "max_act": all_max_act,
        }
    
    @torch.no_grad()
    def predict_steer(self, examples, **kwargs):
        """
        Predict with steering - applies the optimized vector as activation steering
        
        Uses the same format as Model base class for consistency
        """
        self.ax.eval()
        self.tokenizer.padding_side = "left"
        
        batch_size = kwargs.get("batch_size", 64)
        eval_output_length = kwargs.get("eval_output_length", 128)
        temperature = kwargs.get("temperature", 1.0)
        prefix_length = kwargs.get("prefix_length", 1)
        
        all_generations = []
        all_perplexities = []
        
        for i in range(0, len(examples), batch_size):
            batch_examples = examples.iloc[i:i+batch_size]
            input_strings = batch_examples["input"].tolist()
            
            # Get steering factors
            mag = torch.tensor(batch_examples['factor'].tolist()).to(self.device)
            
            # For ReverseSelfIE: We train one vector per concept (saved separately)
            # So idx is always 0 (we only have 1 vector loaded in proj.weight[0])
            idx = torch.zeros_like(mag, dtype=torch.long).to(self.device)
            
            # For ReverseSelfIE, we don't use max_act normalization, just use 1.0
            max_acts = torch.ones_like(mag).to(self.device)
            
            # Tokenize input_strings
            inputs = self.tokenizer(
                input_strings, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            
            # Generate with intervention (matching Model base class format)
            _, generations = self.ax_model.generate(
                inputs, 
                unit_locations=None,  # Use default intervention on prompt
                intervene_on_prompt=True,
                subspaces=[{"idx": idx, "mag": mag, "max_act": max_acts, 
                           "prefix_length": prefix_length}] * self.num_of_layers,
                max_new_tokens=eval_output_length, 
                do_sample=True, 
                temperature=temperature,
            )
            
            # Decode generated text
            input_lengths = [len(input_ids) for input_ids in inputs.input_ids]
            generated_texts = [
                self.tokenizer.decode(generation[input_length:], skip_special_tokens=True)
                for generation, input_length in zip(generations, input_lengths)
            ]
            all_generations += generated_texts
            
            # Calculate perplexity
            batch_input_ids = self.tokenizer(
                generated_texts, return_tensors="pt", padding=True, truncation=True
            ).input_ids.to(self.device)
            batch_attention_mask = (batch_input_ids != self.tokenizer.pad_token_id).float()
            
            outputs = self.model(input_ids=batch_input_ids, attention_mask=batch_attention_mask)
            logits = outputs.logits[:, :-1, :].contiguous()
            target_ids = batch_input_ids[:, 1:].contiguous()
            
            loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
            token_losses = loss_fct(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            token_losses = token_losses.view(batch_input_ids.size(0), -1)
            mask = batch_attention_mask[:, 1:].contiguous()
            
            seq_lengths = mask.sum(dim=1)
            seq_losses = (token_losses * mask).sum(dim=1) / seq_lengths
            seq_perplexities = torch.exp(seq_losses).tolist()
            all_perplexities.extend(seq_perplexities)
        
        return {
            "steered_generation": all_generations,
            "perplexity": all_perplexities,
        }
    
    def save(self, dump_dir, **kwargs):
        """Save the optimized steering vector"""
        os.makedirs(dump_dir, exist_ok=True)
        save_path = os.path.join(dump_dir, f"{self.__str__()}.pt")
        
        # Save the intervention state (which contains the optimized vector)
        torch.save({
            'intervention_state': self.ax.state_dict(),
            'config': {
                'layer': self.layer,
                'steering_layers': self.steering_layers,
                'selfie_scale': self.selfie_scale,
                'selfie_constrain_unit_norm': self.selfie_constrain_unit_norm,
            }
        }, save_path)
        
        logger.warning(f"Saved Reverse SelfIE vector to {save_path}")
    
    def load(self, dump_dir=None, **kwargs):
        """Load the optimized steering vector"""
        if dump_dir is None:
            logger.warning("No dump_dir provided, skipping load")
            return
        
        load_path = os.path.join(dump_dir, f"{self.__str__()}.pt")
        
        if not os.path.exists(load_path):
            logger.warning(f"No saved vector found at {load_path}, will need to train")
            return
        
        # Load checkpoint
        checkpoint = torch.load(load_path, map_location=self.device)
        
        # Restore config
        config = checkpoint.get('config', {})
        self.selfie_scale = config.get('selfie_scale', 3.8)
        self.selfie_constrain_unit_norm = config.get('selfie_constrain_unit_norm', True)
        
        # If ax doesn't exist yet, we need to call make_model first
        if not hasattr(self, 'ax'):
            logger.warning("make_model() not called yet, calling it now for inference")
            mode = kwargs.get('mode', 'latent')
            self.make_model(
                mode=mode,
                low_rank_dimension=1,
                intervention_type="addition",
                selfie_scale=self.selfie_scale,
                selfie_constrain_unit_norm=self.selfie_constrain_unit_norm
            )
        
        # Now load the checkpoint into ax
        self.ax.load_state_dict(checkpoint['intervention_state'])
        logger.warning(f"Loaded Reverse SelfIE vector from {load_path}")
    
    def pre_compute_mean_activations(self, dump_dir, **kwargs):
        """No pre-computation needed for Reverse SelfIE"""
        return {}


