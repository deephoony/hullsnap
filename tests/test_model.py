import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch is not installed')
class ModelSmokeTest(unittest.TestCase):
    @staticmethod
    def inputs(batch=2, length=4, prompt_length=2):
        import torch
        states = torch.zeros(batch, length, 3)
        actions = torch.zeros(batch, length, 2)
        rewards = torch.zeros(batch, length, 1)
        returns = torch.zeros(batch, length, 1)
        times = torch.arange(length).repeat(batch, 1)
        prompt = (
            torch.zeros(batch, prompt_length, 3),
            torch.zeros(batch, prompt_length, 2),
            torch.zeros(batch, prompt_length, 1),
            torch.zeros(batch, prompt_length, dtype=torch.long),
            torch.zeros(batch, prompt_length, 1),
            torch.arange(prompt_length).repeat(batch, 1),
            torch.ones(batch, prompt_length),
        )
        return states, actions, rewards, returns, times, prompt

    def test_prompt_attention_forward(self):
        import torch
        from hullsnap.models.unified_dt import UnifiedDT
        model = UnifiedDT(state_dim=3, act_dim=2, hidden_size=16, max_length=4,
                          max_ep_len=16, n_layer=1, n_head=1, n_inner=64,
                          n_positions=32, activation_function='relu',
                          resid_pdrop=0.0, attn_pdrop=0.0)
        states, actions, rewards, returns, times, _ = self.inputs()
        _, prediction, _ = model(states, actions, rewards, returns, times)
        self.assertEqual(tuple(prediction.shape), (2, 4, 2))

    def test_code_bottleneck_forward(self):
        import torch
        from hullsnap.models.unified_dt import UnifiedDT
        model = UnifiedDT(state_dim=3, act_dim=2, hidden_size=16, max_length=4,
                          max_ep_len=16, mode='context_z', z_dim=5,
                          context_encoder='gru', context_hidden=8,
                          n_layer=1, n_head=1, n_inner=64, n_positions=32,
                          activation_function='relu', resid_pdrop=0.0,
                          attn_pdrop=0.0)
        states, actions, rewards, returns, times, prompt = self.inputs()
        code = model.encode_prompt(prompt)
        _, prediction, _ = model(states, actions, rewards, returns, times,
                                 prompt=prompt)
        self.assertEqual(tuple(code.shape), (2, 5))
        self.assertEqual(tuple(prediction.shape), (2, 4, 2))
        self.assertTrue(torch.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
