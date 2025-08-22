import torch
from safetensors.torch import load_file


transition_dict = {
    'caption_projection.linear_1.bias': 'y_embedder.y_proj.fc1.bias',
    'caption_projection.linear_1.weight': 'y_embedder.y_proj.fc1.weight',
    'caption_projection.linear_2.bias': 'y_embedder.y_proj.fc2.bias',
    'caption_projection.linear_2.weight': 'y_embedder.y_proj.fc2.weight',
    'patch_embed.proj.bias': 'x_embedder.proj.weight',
    'patch_embed.proj.weight': 'x_embedder.proj.weight',
    'time_embed.emb.timestep_embedder.linear_1.bias': 't_embedder.mlp.0.bias',
    'time_embed.emb.timestep_embedder.linear_1.weight': 't_embedder.mlp.0.weight',
    'time_embed.emb.timestep_embedder.linear_2.bias': 't_embedder.mlp.2.bias',
    'time_embed.emb.timestep_embedder.linear_2.weight': 't_embedder.mlp.2.weight',
    'time_embed.linear.bias': 't_block.1.bias',
    'time_embed.linear.weight': 't_block.1.weight',
    'proj_out.bias': 'final_layer.linear.bias',
    'proj_out.weight': 'final_layer.linear.weight',
}

transformer_blocks_transition_dict = {
    #   transformer_blocks.0.   -->   blocks.0.
    # 'attn1.to_q.weight': '',
    # 'attn1.to_k.weight': '',
    # 'attn1.to_v.weight': '', # TODO these 3 are concated into `attn.qkv.weight`
    # 'attn.qkv.weight': torch.cat(['attn1.to_q.weight', 'attn1.to_k.weight', 'attn1.to_v.weight'], dim=0)
    'attn1.to_out.0.bias': 'attn.proj.bias',
    'attn1.to_out.0.weight': 'attn.proj.weight',
    'ff.conv_inverted.bias': 'mlp.inverted_conv.conv.bias',
    'ff.conv_inverted.weight': 'mlp.inverted_conv.conv.weight',
    'ff.conv_depth.bias': 'mlp.depth_conv.conv.bias',
    'ff.conv_depth.weight': 'mlp.depth_conv.conv.weight',
    'ff.conv_point.weight': 'mlp.point_conv.conv.weight',
}

def apply_esd_to_teacher(teacher, esd_weights_path: str):
    print("Loading esd weights from ", esd_weights_path)
    esd_weights = load_file(esd_weights_path)
    print(f"ESD weights len is {len(esd_weights)}")

    # Transition from diffusers architecture names to Sana (library) names
    for prev_name, new_name in transition_dict.items():
        esd_weights[new_name] = esd_weights.pop(prev_name)
    for depth in range(28): # 28 blocks for sana 0.6b
        for prev_name, new_name in transformer_blocks_transition_dict.items():
            esd_weights[f'blocks.{depth}.{new_name}'] = esd_weights.pop(f'transformer_blocks.{depth}.{prev_name}')

        # Apply the self attention chunk / concat properly
        esd_weights[f'blocks.{depth}.attn.qkv.weight'] = torch.cat(
            [
                esd_weights.pop(f'transformer_blocks.{depth}.attn1.to_q.weight'),
                esd_weights.pop(f'transformer_blocks.{depth}.attn1.to_k.weight'),
                esd_weights.pop(f'transformer_blocks.{depth}.attn1.to_v.weight'),
            ], 
            dim=0
        )

    load_result = teacher.load_state_dict(esd_weights, strict=False)
    assert load_result.unexpected_keys == [], load_result.unexpected_keys
    print("Applied ESD weights to the teacher succesfully")
    
