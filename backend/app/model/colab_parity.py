# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# Type hint for "maybe empty".
from typing import Optional

# PyTorch, the library for neural networks.
import torch
# The building blocks for neural network layers.
import torch.nn as nn
# Handy maths functions for neural networks (like softmax).
import torch.nn.functional as F

# The token/MIDI helpers and mood heuristic now live in the torch-free
# ``tokens`` module so the transcription path doesn't import torch. Re-exported
# here for backward compatibility -- existing
# ``from .model.colab_parity import <name>`` sites keep working.
# Bring in the token helpers, so other files can still import them from here.
from .tokens import (  # noqa: F401
    DUR_BINS,
    DUR_OFFSET,
    MOOD_LABELS,
    PAD_TOKEN,
    PITCH_OFFSET,
    TEMPO_BINS,
    TEMPO_OFFSET,
    VOCAB_SIZE,
    heuristic_mood_from_metrics,
    midi_to_tokens,
    tokens_to_bar_idx,
    tokens_to_chord_idx,
    tokens_to_midi,
)


# Turns a chord number into a small list of numbers the model can learn from.
class ChordEmbedding(nn.Module):
    # Set up the layer: one row of numbers for each chord class.
    def __init__(self, n_classes: int = 25, emb_dim: int = 12):
        # Set up the parent class.
        super().__init__()
        # A table that looks up numbers for each chord.
        self.emb = nn.Embedding(n_classes, emb_dim)

    # Look up the numbers for the given chords.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Give them back.
        return self.emb(x)


# Turns a position in the bar into a small list of numbers the model can learn from.
class BarPosEmbedding(nn.Module):
    # Set up the layer: one row of numbers for each bar position.
    def __init__(self, n_bins: int = 8, emb_dim: int = 8):
        # Set up the parent class.
        super().__init__()
        # A table that looks up numbers for each bar position.
        self.emb = nn.Embedding(n_bins, emb_dim)

    # Look up the numbers for the given positions.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Give them back.
        return self.emb(x)


# The ENCODER: reads a melody and squeezes it into a small summary (mu and logvar).
class MelodyEncoder(nn.Module):
    # Set up the encoder.
    def __init__(self, vocab: int, emb_dim: int, hidden: int, latent: int):
        # Set up the parent class.
        super().__init__()
        # A table that turns each token into a list of numbers.
        self.emb = nn.Embedding(vocab, emb_dim, padding_idx=vocab - 1)
        # A GRU: a small network that reads the tokens one after another and remembers them.
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True)
        # A layer that makes the "middle" of the summary (mu).
        self.fc_mu = nn.Linear(hidden, latent)
        # A layer that makes the "spread" of the summary (logvar).
        self.fc_lv = nn.Linear(hidden, latent)

    # Reads a batch of melodies.
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Run the GRU over the tokens. We only keep its final memory.
        _, hidden = self.gru(self.emb(x))
        # Remove the extra dimension.
        hidden = hidden.squeeze(0)
        # Give back the middle (mu) and the spread (logvar).
        return self.fc_mu(hidden), self.fc_lv(hidden)


# The DECODER: turns a summary (plus a condition) back into a melody, one token at a time.
class MelodyDecoder(nn.Module):
    # Set up the decoder.
    def __init__(self, vocab: int, emb_dim: int, hidden: int, latent: int, n_cond: int):
        # Set up the parent class.
        super().__init__()
        # A table that turns each token into a list of numbers.
        self.emb = nn.Embedding(vocab, emb_dim, padding_idx=vocab - 1)
        # A layer that turns the summary and the condition into the GRU's starting memory.
        self.fc_z = nn.Linear(latent + n_cond, hidden)
        # A GRU that writes the next token from the last token and the summary.
        self.gru = nn.GRU(emb_dim + hidden, hidden, batch_first=True)
        # A layer that gives a score for every possible next token.
        self.out = nn.Linear(hidden, vocab)

    # Training mode: writes a melody, sometimes using the real next token ("teacher forcing").
    def forward_teacher(self, z_cond: torch.Tensor, tokens: torch.Tensor, tf: float = 0.5) -> torch.Tensor:
        # Read how many melodies and how long they are.
        batch_size, seq_len = tokens.size()
        # Make the GRU's starting memory from the summary.
        hidden = torch.tanh(self.fc_z(z_cond)).unsqueeze(0)
        # The first real token is the starting point.
        current = tokens[:, 0]
        # The scores we collect at each step.
        logits: list[torch.Tensor] = []
        # Go through each next position.
        for step in range(1, seq_len):
            # Turn the current token into numbers.
            embedded = self.emb(current).unsqueeze(1)
            # The summary, used as extra context at every step.
            context = hidden.squeeze(0).unsqueeze(1).expand(-1, 1, -1)
            # Feed the token and the context to the GRU.
            output, hidden = self.gru(torch.cat([embedded, context], dim=-1), hidden)
            # Get the scores for the next token.
            step_logits = self.out(output.squeeze(1))
            # Save them.
            logits.append(step_logits)
            # Flip a coin: with probability "tf" we use the real next token...
            if torch.rand(1).item() < tf:
                # ...the real one from the training melody...
                current = tokens[:, step]
            # ...otherwise...
            else:
                # ...we use the model's own best guess.
                current = step_logits.argmax(-1)
        # Stack all scores into one result.
        return torch.stack(logits, dim=1)

    # Calling the decoder is the same as training mode.
    def forward(self, z_cond: torch.Tensor, tokens: torch.Tensor, tf: float = 0.5) -> torch.Tensor:
        # Run the training mode.
        return self.forward_teacher(z_cond, tokens, tf)

    # Writes new melodies by picking tokens at random, using the model's scores.
    def sample(
        self,
        # The summary and condition that start the melody.
        z_cond: torch.Tensor,
        # How many tokens to write (129).
        seq_len: int = 129,
        # How random it is. Higher means more surprising.
        temperature: float = 1.0,
        # An optional random-number source, so results can be repeated.
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # How many melodies we write at once.
        batch_size = z_cond.size(0)
        # Which device the data lives on (cpu or gpu).
        device = z_cond.device
        # Make the GRU's starting memory from the summary.
        hidden = torch.tanh(self.fc_z(z_cond)).unsqueeze(0)
        # Start with the token 0.
        current = torch.zeros(batch_size, dtype=torch.long, device=device)
        # The list of tokens we've written so far.
        outputs = [current]
        # The running "how likely was this" score.
        log_probs = torch.zeros(batch_size, device=device)
        # The running "how unsure was the model" score.
        entropies = torch.zeros(batch_size, device=device)
        # Write one token at a time.
        for _ in range(seq_len - 1):
            # Turn the last token into numbers.
            embedded = self.emb(current).unsqueeze(1)
            # The summary as extra context.
            context = hidden.squeeze(0).unsqueeze(1).expand(-1, 1, -1)
            # Feed the token and the context to the GRU.
            output, hidden = self.gru(torch.cat([embedded, context], dim=-1), hidden)
            # Get the scores, and divide by the temperature (a bigger temperature makes the scores flatter).
            logits = self.out(output.squeeze(1)) / max(temperature, 1e-4)
            # Turn the scores into chances that add up to 1 (softmax).
            probs = F.softmax(logits, dim=-1)
            # Pick the next token at random, following those chances. This is what "sample" means.
            current = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            # The (log) chance of the token we picked.
            lp = torch.log(probs.gather(1, current.unsqueeze(1)).squeeze(1) + 1e-8)
            # How unsure the model was at this step.
            ent = -(probs * torch.log(probs + 1e-8)).sum(-1)
            # Add the chance to the running total.
            log_probs = log_probs + lp
            # Add the unsureness to the running total.
            entropies = entropies + ent
            # Add the new token to the melody.
            outputs.append(current)
        # Give back the tokens, the chance score, and the average unsureness.
        return torch.stack(outputs, dim=1), log_probs, entropies / max(seq_len - 1, 1)

    # Switches off learning bookkeeping, because we're only using the model, not training it.
    @torch.no_grad()
    # Writes a melody and gives back only the tokens.
    def generate(self, z_cond: torch.Tensor, seq_len: int = 128, temperature: float = 1.0) -> torch.Tensor:
        # Use sample() and keep only the tokens.
        tokens, _, _ = self.sample(z_cond, seq_len=seq_len, temperature=temperature)
        # Give them back.
        return tokens

    # Works out how likely a given melody is under the model (used for training).
    def sequence_log_prob(
        self, z_cond: torch.Tensor, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Get the scores for each token, with the real melody as input.
        logits = self.forward_teacher(z_cond, tokens, tf=1.0)
        # Turn the scores into log chances.
        log_p = F.log_softmax(logits, dim=-1)
        # The tokens we want to predict (all but the first).
        target = tokens[:, 1:]
        # The chance the model gave to each real token.
        lp = log_p.gather(2, target.unsqueeze(2)).squeeze(2)
        # Ignore the padding tokens.
        mask = (target != PAD_TOKEN).float()
        # Add up the chances over the melody.
        log_probs = (lp * mask).sum(-1)
        # How unsure the model was at each step.
        entropy = -(F.softmax(logits, dim=-1) * log_p).sum(-1)
        # The average unsureness over the real tokens.
        mean_entropy = (entropy * mask).sum(-1) / (mask.sum(-1) + 1e-8)
        # Give back both numbers.
        return log_probs, mean_entropy


# The CVAE: the whole model, with an encoder and a decoder.
class MelodyCVAE(nn.Module):
    # Set up the model from a dictionary of settings.
    def __init__(self, cfg: dict):
        # Set up the parent class.
        super().__init__()
        # The number of different tokens.
        vocab = int(cfg.get("vocab", 177))
        # The size of the token's list of numbers.
        emb_dim = int(cfg.get("emb_dim", 48))
        # The size of the GRU's memory.
        hidden = int(cfg.get("hidden", 128))
        # The size of the summary (32 numbers).
        latent = int(cfg.get("latent_dim", 32))
        # The number of moods.
        n_moods = int(cfg.get("n_moods", 3))
        # Use the chord as a clue?
        use_chord = bool(cfg.get("use_chord_cond", True))
        # Use the bar position as a clue?
        use_bar = bool(cfg.get("use_bar_cond", True))
        # The size of the chord clue (0 if we don't use it).
        chord_emb_dim = int(cfg.get("chord_emb_dim", 12)) if use_chord else 0
        # The size of the bar clue (0 if we don't use it).
        bar_emb_dim = int(cfg.get("bar_emb_dim", 8)) if use_bar else 0
        # How many chord classes there are.
        n_chord_classes = int(cfg.get("n_chord_classes", 25))
        # How many bar positions there are.
        n_bar_bins = int(cfg.get("n_bar_bins", 8))

        # Remember the settings we need later.
        self.latent = latent
        # Remember the number of moods.
        self.n_moods = n_moods
        # Remember if we use chords.
        self.use_chord = use_chord
        # Remember if we use bar positions.
        self.use_bar = use_bar
        # Remember the size of the chord clue.
        self.chord_emb_dim = chord_emb_dim
        # Remember the size of the bar clue.
        self.bar_emb_dim = bar_emb_dim

        # Make the chord clue layer, if we use it.
        self.chord_emb = ChordEmbedding(n_chord_classes, chord_emb_dim) if use_chord else None
        # Make the bar clue layer, if we use it.
        self.bar_emb = BarPosEmbedding(n_bar_bins, bar_emb_dim) if use_bar else None

        # The total size of the condition: mood, chord and bar together.
        n_cond = n_moods + chord_emb_dim + bar_emb_dim
        # Make the encoder.
        self.encoder = MelodyEncoder(vocab, emb_dim, hidden, latent)
        # Make the decoder.
        self.decoder = MelodyDecoder(vocab, emb_dim, hidden, latent, n_cond)

    # Picks a point near the middle (mu), using the spread, with some random noise.
    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # Mix mu with random noise scaled by the spread.
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)

    # Builds the condition from the mood, the chord and the bar position.
    def build_cond(
        self,
        mood_oh: torch.Tensor,
        chord_idx: Optional[torch.Tensor] = None,
        bar_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Start with the mood.
        parts = [mood_oh]
        # If we use chords and got one, add its numbers.
        if self.use_chord and chord_idx is not None and self.chord_emb is not None:
            # Add the chord's numbers.
            parts.append(self.chord_emb(chord_idx))
        # If we use bar positions and got one, add its numbers.
        if self.use_bar and bar_idx is not None and self.bar_emb is not None:
            # Add the bar position's numbers.
            parts.append(self.bar_emb(bar_idx))
        # Glue all parts together into one list.
        return torch.cat(parts, dim=-1)

    # Gives the middle (mu) of a melody's summary. We use this at generation time.
    def encode_mu(self, tokens: torch.Tensor) -> torch.Tensor:
        # Run the encoder and keep mu.
        mu, _ = self.encoder(tokens)
        # Give it back.
        return mu

    # Training mode for the whole model.
    def forward(
        self,
        tokens: torch.Tensor,
        mood_oh: torch.Tensor,
        chord_idx: Optional[torch.Tensor] = None,
        bar_idx: Optional[torch.Tensor] = None,
        tf: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Squeeze the melody into mu and logvar.
        mu, logvar = self.encoder(tokens)
        # Pick a point near mu, with noise.
        z = self.reparameterise(mu, logvar)
        # Build the condition.
        cond = self.build_cond(mood_oh, chord_idx, bar_idx)
        # Decode the melody back from the point plus the condition. Give back the scores, mu and logvar too.
        return self.decoder.forward_teacher(torch.cat([z, cond], dim=-1), tokens, tf), mu, logvar


# Squeezes a mel spectrogram (a picture of sound) into a short list of numbers.
class MelStateEncoder(nn.Module):
    # Set up the layer with the sizes.
    def __init__(self, mel_bins: int = 80, T_win: int = 32, enc_dim: int = 96):
        # Set up the parent class.
        super().__init__()
        # A small network of layers, run one after another.
        self.net = nn.Sequential(
            # A layer that looks at short pieces of the sound picture.
            nn.Conv1d(mel_bins, 48, kernel_size=3, padding=1),
            # A non-linear step, so the network can learn curves.
            nn.ReLU(),
            # Another look at slightly bigger patterns.
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            # Another non-linear step.
            nn.ReLU(),
            # Average over time, so one summary remains.
            nn.AdaptiveAvgPool1d(1),
            # Flatten into one list.
            nn.Flatten(),
            # Shrink to the summary size.
            nn.Linear(64, enc_dim),
            # Keep the numbers in a steady range.
            nn.LayerNorm(enc_dim),
        )

    # Run the sound picture through the network.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Give back the summary.
        return self.net(x)


# The DISCRIMINATOR: judges if a change from one state to the next looks real.
class TransitionDiscriminator(nn.Module):
    # Set up the layer with the size.
    def __init__(self, enc_dim: int = 96):
        # Set up the parent class.
        super().__init__()
        # A small network of layers.
        self.net = nn.Sequential(
            # Takes two summaries glued together.
            nn.Linear(enc_dim * 2, 128),
            # A non-linear step.
            nn.ReLU(),
            # Shrink the list.
            nn.Linear(128, 64),
            # A non-linear step.
            nn.ReLU(),
            # One number: how real it looks.
            nn.Linear(64, 1),
        )

    def forward(self, s_enc: torch.Tensor, sp_enc: torch.Tensor) -> torch.Tensor:
        # Run both summaries through the network.
        return self.net(torch.cat([s_enc, sp_enc], dim=-1))

    # Switch off learning bookkeeping.
    @torch.no_grad()
    # The reward: a higher number means "looks more real".
    def reward(self, s_enc: torch.Tensor, sp_enc: torch.Tensor) -> torch.Tensor:
        # Turn the score into a chance between 0 and 1.
        prob = torch.sigmoid(self.net(torch.cat([s_enc, sp_enc], dim=-1)))
        # The reward is bigger when the chance of being real is bigger.
        return -torch.log(1.0 - prob + 1e-8).squeeze(-1)


# MINE: a small network that estimates how much two things tell each other (mutual information).
class MINENetwork(nn.Module):
    # Set up the layer with the sizes.
    def __init__(self, sa_dim: int, sp_dim: int, hidden: int = 96):
        # Set up the parent class.
        super().__init__()
        # A small network of layers.
        self.T = nn.Sequential(
            # Takes two things glued together.
            nn.Linear(sa_dim + sp_dim, hidden),
            # A non-linear step.
            nn.ELU(),
            # Shrink the list.
            nn.Linear(hidden, hidden),
            # A non-linear step.
            nn.ELU(),
            # One number as the answer.
            nn.Linear(hidden, 1),
        )
        # A running average, stored with the model.
        self.register_buffer("ema_et", torch.tensor(1.0))
        # How slowly the running average changes.
        self.ema_decay = 0.99

    # Runs the two lists through the network.
    def forward(self, sa: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
        # How many examples we have.
        batch_size = sa.size(0)
        # The score for the real pairs.
        t_joint = self.T(torch.cat([sa, sp], dim=-1))
        # Shuffle the second list, to make "fake" pairs.
        sp_shuf = sp[torch.randperm(batch_size, device=sa.device)]
        # The score for the fake pairs.
        t_marginal = self.T(torch.cat([sa, sp_shuf], dim=-1))
        # The exponential of that score.
        et = torch.exp(t_marginal)
        # Don't track learning for this next step.
        with torch.no_grad():
            # Update the running average slowly.
            self.ema_et = self.ema_decay * self.ema_et + (1 - self.ema_decay) * et.mean()
        # Give back the estimate of how much the two lists are connected.
        return t_joint.mean() - (et / (self.ema_et + 1e-8)).mean()


# The actor-critic: the part trained with PPO. The actor suggests a nudge, the critic estimates the value.
class ActorCritic(nn.Module):
    # Set up the layer with the sizes.
    def __init__(self, enc_dim: int = 96, latent_dim: int = 32, hidden: int = 128):
        # Set up the parent class.
        super().__init__()
        # The actor: a small network that suggests the nudge.
        self.actor = nn.Sequential(
            # Takes the state summary.
            nn.Linear(enc_dim, hidden),
            # A non-linear step.
            nn.Tanh(),
            # Gives one number for each of the 32 summary dimensions.
            nn.Linear(hidden, latent_dim),
        )
        # How wide the random nudge can be (learned).
        self.log_std = nn.Parameter(torch.zeros(latent_dim))
        # The critic: a small network that guesses how good the situation is.
        self.critic = nn.Sequential(
            # Takes the state summary.
            nn.Linear(enc_dim, hidden),
            # A non-linear step.
            nn.Tanh(),
            # Gives one number: the guessed value.
            nn.Linear(hidden, 1),
        )

    # Gives the distribution of nudges and the critic's value.
    def dist_and_value(
        self, s_enc: torch.Tensor
    ) -> tuple[torch.distributions.Normal, torch.Tensor]:
        # The middle of the nudge (the actor's suggestion).
        mu = self.actor(s_enc)
        # The spread of the nudge.
        std = self.log_std.exp().expand_as(mu)
        # The critic's guess.
        value = self.critic(s_enc).squeeze(-1)
        # Give back the distribution (a bell curve) and the value.
        return torch.distributions.Normal(mu, std), value

    # Gives only the distribution of nudges.
    def get_dist(self, s_enc: torch.Tensor) -> torch.distributions.Normal:
        # Get the distribution and ignore the value.
        dist, _ = self.dist_and_value(s_enc)
        # Give it back.
        return dist

    # Gives the middle, the spread and the value.
    def forward(self, s_enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The middle of the nudge.
        mu = self.actor(s_enc)
        # The spread of the nudge.
        std = self.log_std.exp().expand_as(mu)
        # The critic's guess.
        value = self.critic(s_enc).squeeze(-1)
        # Give back all three.
        return mu, std, value


# Another name for the same class, so older code keeps working.
MelodyPPOActorCritic = ActorCritic


# Builds a "one-hot" list for each mood (like [0, 1, 0] for the second mood).
def build_mood_onehot(
    mood_idx_list: list[int],
    n_moods: int = 3,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    # How many moods are in the list.
    B = len(mood_idx_list)
    # Start with all zeros.
    oh = torch.zeros(B, n_moods, device=device)
    # Go through each mood number.
    for i, idx in enumerate(mood_idx_list):
        # Put a 1 in the right place (and keep the number in a safe range).
        oh[i, max(0, min(int(idx), n_moods - 1))] = 1.0
    # Give back the one-hot list.
    return oh
