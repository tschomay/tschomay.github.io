---
layout: post
title: "Every chatbot is just guessing the next word. Guess along."
---

In [my word-arrows post](/2026/11/29/word-arrows.html) every word became an arrow, a list of numbers where similar meanings point in similar directions. That's the first thing a language model does to your text. This post is about what it does next, and the honest answer is less magical than it feels: it looks at the text so far and guesses the next word. Then it adds that word and guesses again. Everything else is about making the guess good. Four hands-on steps, using the same sixty toy sentences as last time, so you can watch exactly where the simple approach runs out and what a language model does instead.

<link rel="stylesheet" href="/assets/css/fourier.css">
<link rel="stylesheet" href="/assets/css/embeddings.css">
<link rel="stylesheet" href="/assets/css/llm.css">

<details class="em-corpus">
  <summary>The whole corpus <span class="em-corpus-n">(60 sentences)</span></summary>
  <ol></ol>
  <p class="fx-legend">Generated from a few dozen short phrases, so every pattern shows up the same number of times. Same corpus as my word-arrows post.</p>
</details>

## 1. Chop the text into pieces

A model doesn't read letters or words. It reads *tokens*, and someone has to decide what those are. Letters are too small: every sentence becomes a long string of them, and a single letter means almost nothing. Whole words are too big: there's always a word you never saw, and *kingdoms* would be a total stranger even if you knew *kingdom*. The usual answer is in between, and it's learned by counting. Start with letters. Find the pair that sits side by side most often in the corpus, glue it into a new piece, and repeat. That's *byte-pair encoding*. The slider is how many merges it has learned from our sixty sentences.

<div class="fx" data-fx="bpe">
  <p class="eyebrow">Step 1 · Learn the pieces</p>
  <input class="lm-input" name="text" type="text" value="the queen wears a golden crown" autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Text to split into tokens">
  <div class="lm-try"><span>or try</span>
    <button type="button" class="em-chip" data-try="the queen wears a golden crown">the queen…</button>
    <button type="button" class="em-chip" data-try="kingdoms">kingdoms</button>
    <button type="button" class="em-chip" data-try="strawberry">strawberry</button>
    <button type="button" class="em-chip" data-try="The King">The King</button>
  </div>
  <div class="lm-toks" aria-live="polite"></div>
  <div class="fx-bar"><span class="fx-score"></span></div>
  <label class="fx-row"><span class="fx-k">Merges</span><input type="range" name="k" min="0" max="281" step="1" value="40" /><output for="k"></output></label>
  <p class="fx-eq fx-eq-foot"></p>
  <p class="fx-note" aria-live="polite"></p>
</div>

The first merge is *h* + *e*, and *the* is a single token by merge 2, *and* by merge 4. Common words go first because they're common, not because anything knows they're words: *king* is whole by merge 38, *queen* not until 76. After all 281 merges every word in the corpus is one token, and the corpus has shrunk from 2,779 tokens to 728. Now type something it never saw. *Kingdoms* becomes *kingdom* + *s*, which is exactly what you'd want. *Strawberry* falls into eight pieces, and that's the real reason chatbots famously flub “how many r's are in strawberry?” They never see the letters. They see pieces, and the r's are buried inside them. *The* with a capital T doesn't match *the* either, so it splits into *T* + *he*.

Real tokenizers work the same way, trained on far more text, with a hundred thousand or more pieces. They start from raw bytes instead of letters, so nothing is ever unknown, and they fold the space into the piece (“ queen”). In English a token averages about three-quarters of a word. In our corpus, fully merged, every token is a whole word, so from here on I'll just say “word.”

## 2. Guess the next word

The simplest way to guess what comes next is to count. Look at the last word, find every place it shows up in the corpus, and tally what came after it. If that's too forgetful, look at the last two words instead, or three. Below, the highlighted words are the ones it's looking at, and the bars are its guess: the probability of each word coming next. Tap a word to add it to the sentence.

<div class="fx" data-fx="next">
  <p class="eyebrow">Step 2 · Count what comes next</p>
  <p class="lm-prompt" aria-live="polite"></p>
  <label class="fx-row"><span class="fx-k">Look back</span><input type="range" name="n" min="1" max="6" step="1" value="1" /><output for="n"></output></label>
  <p class="em-cap">what came next, every time those words showed up · tap one to add it</p>
  <div class="em-bars" data-bars="next"></div>
  <p class="fx-note" aria-live="polite"></p>
  <div class="fx-bar">
    <button type="button" class="btn" data-act="undo">Undo</button>
    <button type="button" class="btn" data-act="reset">Back to the queen</button>
    <button type="button" class="btn" data-act="clear">Blank page</button>
  </div>
</div>

Looking back one word, all it sees is *and*, and after *and* the corpus has *he* and *she* 22% each, plus a pile of verbs. Two words back it sees *crown and*: now it's sure a pronoun comes next, but it's a coin flip which one, because kings wear crowns too. Three, four, five words back, still 50/50. The word that settles it, *queen*, is six words back, and until the window reaches it, counting can't know. At six it says *she*, 100%, but notice why. There's only one thing that has ever followed those six words. It isn't predicting anymore, it's quoting.

This, give or take, is the whole contract of a language model: text in, a probability for every possible next token out. Claude Shannon was building these counting models by hand in 1948, flipping through books to find what followed each word. Everything since has been about making those probabilities better.

## 3. Roll the dice and repeat

To write a sentence, pick a next word using those probabilities, add it, and ask again, until it picks the end. The picking matters. *Temperature* is the knob: at 0 it always takes the most likely word, at 1 it rolls the dice using the probabilities exactly as counted, and above 1 it evens them out so long shots come up more often. Write a few sentences, or write a hundred and get a tally.

<div class="fx" data-fx="write">
  <p class="eyebrow">Step 3 · Write on repeat</p>
  <label class="fx-row"><span class="fx-k">Look back</span><input type="range" name="n" min="1" max="6" step="1" value="2" /><output for="n"></output></label>
  <label class="fx-row"><span class="fx-k">Temp</span><input type="range" name="temp" min="0" max="2" step="0.1" value="1" /><output for="temp"></output></label>
  <div class="fx-bar">
    <button type="button" class="btn solid" data-act="one">Write a sentence</button>
    <button type="button" class="btn" data-act="many">Write 100</button>
  </div>
  <div class="fx-bar"><span class="fx-score" aria-live="polite"></span></div>
  <ol class="lm-out" aria-live="polite"></ol>
  <p class="fx-note" aria-live="polite"></p>
  <p class="fx-legend"><b>copied</b> = word for word from the corpus · <b>mix-up</b> = names a queen, then calls her he (or the reverse)</p>
</div>

Start at temperature 0 and one word back. It writes *the king and he is the king and he is the king…* and never stops, because the top word after *the* is *king*, then *and*, *he*, *is*, and *the* again, and around it goes. Always taking the safest word is a great way to get stuck, which is why chatbots roll the dice. Two words back at temperature 1, it writes things like *he is the queen wears a golden crown*, and a hundred sentences will have around a third mixing up *he* and *she*. Turn the temperature up and the mix-ups climb. Six words back, the mix-ups vanish, but about 70% of what it writes is copied word for word, and the rest is copies stitched together.

That's the trap. A short memory forgets who the sentence is about. A long memory just recites, because almost every six-word run it has seen happened once. And it gets worse with real text: no library is big enough to have seen every six-word run, never mind every six-hundred-word one. Counting also treats words as unrelated symbols. Everything it learned about the queen tells it nothing about the princess.

## 4. Let the blank look back

My word-arrows post already fixed that last problem: give every word an arrow, and similar words get similar arrows. The other fix is to stop using a fixed window. Instead, let the blank look at *every* earlier word and decide how much each one matters. That's *attention*, the idea at the heart of every modern language model (it's the “T” in GPT, the transformer).

Here's how one attention step works. The blank has a *query*: an arrow for what it's looking for. Every earlier word has a *key*: an arrow for what it offers. The score for each word is how well the two line up (the dot product, which is cosine similarity from my last post without dividing out the lengths). The scores get turned into weights that add up to 100%, and the blank collects a blend of the words' arrows by those weights. The Focus slider multiplies the scores before they become weights, so turning it up lets the best match take more of the 100%.

I built this one by hand, the way I built the dials in step 1 of my word-arrows post. Each person's arrow is those same dials (royal, female, young) plus a fourth, “is a person.” Every other word gets an empty arrow. The query is “find me a person.” Pick who the sentence is about and what they do, and add more to push them further back.

<div class="fx" data-fx="attend">
  <p class="eyebrow">Step 4 · One attention head</p>
  <div class="em-chips" data-chips="who"></div>
  <div class="lm-phrase">
    <select name="phrase" aria-label="What they do"></select>
    <button type="button" class="btn" data-act="add">+ and…</button>
    <button type="button" class="btn" data-act="drop">− remove</button>
  </div>
  <p class="em-cap">how much the blank looks at each word</p>
  <p class="lm-attn" aria-live="polite"></p>
  <label class="fx-row"><span class="fx-k">Focus</span><input type="range" name="focus" min="0" max="6" step="0.1" value="3" /><output for="focus"></output></label>
  <div class="em-two">
    <div>
      <p class="em-cap">what the blank now knows</p>
      <div class="em-bars" data-bars="knows"></div>
    </div>
    <div>
      <p class="em-cap">its guess for the blank</p>
      <div class="em-bars" data-bars="guess"></div>
    </div>
  </div>
  <p class="lm-cmp"></p>
  <p class="fx-eq fx-eq-foot"></p>
  <p class="fx-note" aria-live="polite"></p>
</div>

With the queen wearing her crown, 77% of the blank's attention lands on *queen*, the blend reads royal, female, grown-up, and it guesses *she* at 99%. Counting gets this one too, but only because that exact sentence is in the corpus. Now have the queen walk down the street. Counting has never seen a queen do that, so it has nothing. Attention doesn't care. It never looked for those exact words, it looked for an arrow that lines up with “person,” and found her. Add a few more things she does and push her twenty-odd words back: counting is hopeless, and attention still finds her. Distance doesn't matter at all. What matters is how many other words are competing for the 100%, which is why at Focus 0, where every word gets an equal share, the longest sentence barely leans toward *she*.

## What a real one adds

A real language model is this, many times over. The design is called a *transformer*. Each token's arrow has thousands of numbers, not four. It passes through a stack of dozens of layers, and each layer has dozens of attention heads. Between attention steps, a small network works on each arrow by itself. Every arrow also gets stamped with its position, because my head would treat *queen* the same anywhere in the sentence. After the last layer, the final token's arrow, which by now has soaked up the whole context, is compared against every token in the vocabulary, and that comparison becomes the next-word probabilities, like the ones in step 2.

In my hand-built head, I wrote the query myself. In a real model, nobody does. Each head has three tables of numbers that turn every token's arrow into its query, key, and value (I used one arrow for all three jobs to keep it to one picture). So the query is computed from the token itself: in a trained model, the arrow for *and* in “golden crown and” might get turned into a query that works like “find me a person,” but nobody wrote that down.

Those tables, along with every other number inside the model, are its *parameters* (also called weights), and a big model can have hundreds of billions of them. Nobody sets them by hand. *Pretraining* starts them all at random, then reads through trillions of tokens, and at every one it nudges each parameter a little so the actual next token gets a little more likely. That one goal is the only instruction. When researchers look inside trained models, they find heads that do jobs you could name, like linking a pronoun back to its noun, closing a quote, or copying a name that came up earlier. Plenty of others do something nobody has a tidy name for. Either way, nobody asked for any of them.

When you chat with one, your message is chopped into tokens, and then it's step 3: guess, roll, append, repeat, until it picks the token that means “my turn is over.”

Last time, meaning was a direction. This time, context is a blend of directions, picked by how well they line up with what you're looking for. If you want the hands-on version of where those arrows come from, start with [my word-arrows post](/2026/11/29/word-arrows.html). If you want another idea built from a pile of simple parts, [my Fourier post](/2026/10/10/fourier-by-hand.html) does it with sine waves.

<script src="/assets/js/llm.js" defer></script>
