---
layout: post
title: "Every word is just an arrow. Build some."
---

LLMs and natural language processing have changed the way we talk to computers, but they still feel like magic. I wanted to make some of the fundamentals more tangible, starting with the one underneath almost everything else: text embeddings. An embedding turns every word into a list of numbers, an arrow, so that words with similar meanings point in similar directions. Embeddings are under semantic search, recommendations, and the first thing a language model does to your text. That sounds like it should take a giant neural network. It doesn’t. The oldest version that works is two moves: count which words show up together, then compress the counts. Five hands-on steps to learn for yourself.

<link rel="stylesheet" href="/assets/css/fourier.css">
<link rel="stylesheet" href="/assets/css/embeddings.css">

## 1. Build the arrows by hand

Start by cheating. Pick three questions you can ask about a word for a person (how royal? how female? how young?) and score each word from −1 to 1. That’s a vector: *king* is (1, −1, −1). How similar two words are is the angle between their arrows, and *cosine similarity* is just the cosine of that angle: 1 means same direction, 0 means unrelated, −1 means opposite. Pick a word, move its dials, and watch who it ends up next to.

<div class="fx" data-fx="cube">
  <p class="eyebrow">Step 1 · Three hand-made dials</p>
  <div class="em-split">
    <canvas class="em-cube" tabindex="0" role="img" aria-label="Eight word vectors drawn as arrows in three dimensions: royal, female, young. Drag or use arrow keys to rotate."></canvas>
    <div class="em-stack">
      <div class="em-chips" data-chips="cube"></div>
      <label class="fx-row"><span class="fx-k">Royal</span><input type="range" name="d0" min="-1" max="1" step="0.05" value="1" /><output for="d0"></output></label>
      <label class="fx-row"><span class="fx-k">Female</span><input type="range" name="d1" min="-1" max="1" step="0.05" value="-1" /><output for="d1"></output></label>
      <label class="fx-row"><span class="fx-k">Young</span><input type="range" name="d2" min="-1" max="1" step="0.05" value="-1" /><output for="d2"></output></label>
    </div>
  </div>
  <p class="em-cap">cosine similarity to every other word</p>
  <div class="em-bars" data-bars="cube"></div>
  <p class="fx-eq fx-eq-foot"></p>
  <p class="fx-note" aria-live="polite"></p>
  <div class="fx-bar"><button type="button" class="btn" data-act="reset">Reset all words</button></div>
  <p class="fx-legend">drag the cube to turn it · <b>bright</b> arrow = the word you picked, teal = its closest neighbor · double-tap a slider to put it back</p>
</div>

Two things are worth noticing. First, the line under the bars: *king − man + woman* lands exactly on *queen*. Subtracting *man* and adding *woman* flips the one dial they disagree on and leaves “royal” alone. That’s the famous embedding party trick, and in a hand-built space it isn’t a trick at all. It’s subtraction. Second, the catch: you invented the dials and scored every word yourself. That works for eight words. It’s hopeless for fifty thousand, and you’d never think of most of the dials that matter.

## 2. Let the sentences fill in the numbers

The way out is an old idea from linguistics: “you shall know a word by the company it keeps” (J. R. Firth, 1957). Don’t ask what *king* means. Count which words show up around it. Below is a tiny corpus about royals, regular people, and pets, and nobody told it what “royal” or “young” means. Each word’s vector is now a row of counts, with one number for every word in the corpus.

<details class="em-corpus">
  <summary>The whole corpus <span class="em-corpus-n"></span></summary>
  <ol></ol>
  <p class="fx-legend">Generated from a few dozen short phrases, so every pattern shows up the same number of times. Real text is messier, but it works the same way.</p>
</details>

<div class="fx" data-fx="counts">
  <p class="eyebrow">Step 2 · Count the company</p>
  <div class="em-chips" data-chips="counts"></div>
  <div class="fx-bar em-seg" role="group" aria-label="What to count">
    <button type="button" class="btn" data-mode="raw" aria-pressed="true">Raw counts</button>
    <button type="button" class="btn" data-mode="ppmi" aria-pressed="false">Surprise (PPMI)</button>
  </div>
  <label class="fx-row"><span class="fx-k">Window</span><input type="range" name="win" min="1" max="6" step="1" value="6" /><output for="win"></output></label>
  <div class="em-two">
    <div>
      <p class="em-cap">its biggest numbers: words it’s seen near</p>
      <div class="em-bars" data-bars="ctx"></div>
    </div>
    <div>
      <p class="em-cap">closest words, by cosine of those rows</p>
      <div class="em-bars" data-bars="nn"></div>
    </div>
  </div>
  <p class="fx-note" aria-live="polite"></p>
</div>

Raw counts are mostly grammar. Every word sits next to *the* and *and*, so every row looks alike, and the neighbors sort themselves by pronoun more than by meaning. The fix is a better question: not “how often do these two show up together?” but “how much more often than chance?” That’s pointwise mutual information, or PMI: the log of how often you saw the pair over how often you’d expect it if the two words were unrelated. Negative values get clipped to zero, which is the P in PPMI. *The* is near everything, so seeing it near *king* is no surprise and scores about zero. *Crown* only turns up near royals, so it scores high. Flip to Surprise and the neighbors snap into place.

The window slider is the other choice hiding in here: how close does a word have to be to count as company? Shrink it to ±1 and each row mostly records the word right before, usually *the*, and the second half of a long sentence never gets counted. Everything below uses whole sentences.

## 3. Keep only the strongest patterns

Those rows work, but they’re long and mostly zeros, and every word gets its own column: *crown* and *throne* are separate, unrelated slots even though here they mean nearly the same thing. This is a job for singular value decomposition (SVD), the tool I used in [my 2017 post](/2017/10/09/SVD_Introduction.html) to pull a clean signal out of noisy data. Hand SVD a big table and it finds the few patterns that explain most of it, ranked strongest first, and you keep as many as you like. Our table is the surprise scores from step 2: one row for each of our twelve words, one column for every word in the corpus, counted over whole sentences. Each strip below is one pattern it found, and the dots are where our twelve words land on it. The slider, *k*, is how many patterns you keep. Each word’s new arrow is just its position on the kept strips, so pick a word and watch what it gets confused with as you add patterns.

<div class="fx" data-fx="svd" data-mode="patterns">
  <p class="eyebrow">Step 3 · Keep k patterns</p>
  <div class="em-chips" data-chips="svd"></div>
  <canvas class="em-strips" role="img" aria-label="Each pattern SVD found, as a number line with the twelve words placed on it"></canvas>
  <p class="fx-legend">each strip = one pattern, strongest on top · the words at either end are what it’s about · <b>labeled</b> dot = the word you picked</p>
  <label class="fx-row"><span class="fx-k">Keep k</span><input type="range" name="k" min="1" max="8" step="1" value="2" /><output for="k"></output></label>
  <p class="em-cap">closest words, using only the kept patterns</p>
  <div class="em-bars" data-bars="ana"></div>
  <p class="fx-eq fx-eq-foot"></p>
  <p class="fx-note" aria-live="polite"></p>
</div>

Look at the order SVD finds things in. The two biggest patterns are just “is this a pet?” and “is this a person?”, because the two groups share almost no words. Then cats versus dogs, then young pets versus grown ones. Royals versus commoners only shows up fifth, kids versus grown-ups sixth, and males versus females seventh. That last one is the faintest real pattern, because the only words that carry it are four pronouns. Nobody labeled any of these. The names at the ends of each strip are just whichever words ended up there.

If you want to dig into the math, the thread to pull is that keeping the top *k* patterns gives the closest possible *k*-number summary of the whole table (the Eckart–Young theorem). Each word’s arrow is its row of that summary.

## 4. Do arithmetic with the arrows

In step 1, *king − man + woman = queen* worked because I built the dials to make it work. These arrows were built by counting, with no dials designed by anyone. Pick three words and see whether the arithmetic still holds, and how many patterns it needs.

<div class="fx" data-fx="svd">
  <p class="eyebrow">Step 4 · Word arithmetic</p>
  <canvas class="em-strips" role="img" aria-label="Each pattern SVD found, as a number line with the analogy words placed on it"></canvas>
  <p class="fx-legend">same strips as step 3 · <b>labeled</b> dots = the three words you picked and the answer</p>
  <label class="fx-row"><span class="fx-k">Keep k</span><input type="range" name="k" min="1" max="8" step="1" value="3" /><output for="k"></output></label>
  <div class="em-analogy">
    <select name="a" aria-label="first word"></select><span>is to</span>
    <select name="b" aria-label="second word"></select><span>as</span>
    <select name="c" aria-label="third word"></select><span>is to …</span>
  </div>
  <div class="em-bars" data-bars="ana"></div>
  <p class="fx-eq fx-eq-foot"></p>
  <p class="fx-note" aria-live="polite"></p>
</div>

It holds, but only with enough patterns. With three kept, *man : king :: woman : ?* is a five-way tie: the vectors know “person” and not much else. At 6 it answers *queen*, but for the wrong reason. Gender isn’t in the vectors yet, so king − man + woman is just *king* again, and *queen* happens to be the closest word it’s allowed to pick. Switch to *man : boy :: king : ?* and at 6 you get a dead tie between *prince* and *princess*. Pattern #7 is what breaks it. Try *man : boy :: dog : ?* too. It crosses from people to pets and lands on *puppy*, by a hair, because the only things a boy and a puppy share in this corpus are playing and naps.

## 5. Search by meaning

Here’s where it earns its keep. Below are twelve sentences, each describing one of our words without using it. Pick a word to search for. Keyword search finds nothing, because none of these sentences contain any of the twelve words. Embedding search scores each sentence by the cosine between the query word’s arrow and the sentence’s arrow. SVD gives every *context* word an arrow too, at no extra cost, so a sentence’s arrow is just the average direction of its words.

<div class="fx" data-fx="search">
  <p class="eyebrow">Step 5 · Search without keywords</p>
  <div class="em-chips" data-chips="search"></div>
  <p class="em-kw"></p>
  <div class="em-results"></div>
  <label class="fx-row"><span class="fx-k">Keep k</span><input type="range" name="k" min="1" max="8" step="1" value="7" /><output for="k"></output></label>
  <p class="fx-note" aria-live="polite"></p>
</div>

At *k* = 7, every query puts its own description on top. Drop *k* and watch it blur. At 6 it starts mixing up genders: search for *king* and the queen’s sentence wins, search for *boy* and you get the girl’s, since he versus she is pattern #7. At 3 it can tell people from pets and nothing else. That’s the trade the dial makes. Fewer numbers per word is cheaper and smooths out noise, but past some point you’re throwing away the distinctions you came for.

That’s the whole trick, and it scales. Swap sixty sentences for a few billion and twelve words for a hundred thousand. Then swap counting plus SVD for a small neural network that learns the arrows by guessing each word’s neighbors. That’s word2vec, and it turns out to be quietly factoring nearly the same PMI table you just built (Levy & Goldberg, “Neural Word Embedding as Implicit Matrix Factorization,” 2014). Modern embedding models go further and give a word a different arrow depending on the sentence it’s in, but the promise is the one from step 1: meaning as a direction, similarity as an angle.

If you liked this, [my Fourier post](/2026/10/10/fourier-by-hand.html) gives signals the same hands-on treatment, and the two make a good pair. Fourier rebuilds a signal from a fixed set of building blocks, sine waves. SVD finds the building blocks your data actually uses. For this little corpus, it wanted seven.

<script src="/assets/js/embeddings.js" defer></script>
