import torch


class BetaAdapter:


    @staticmethod
    def sequence_adapter(x):
        """
        Sequence adapter:
        - Accepts variable-length sequences
        - Leaves padding to SimpleAI
        """
    
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
    
        return x
    
    @staticmethod
    def vision_adapter(x):
        """
        Vision adapter:
        - Flattens image input
        - Leaves already-flat input unchanged
        """

        # If image (batch, channels, height, width)
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)

        return x