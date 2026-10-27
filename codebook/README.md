# codebook

The coding manual, exactly as it was used. One file.

**`coder_instructions.md`** — the written instructions that define the eight
categories. The four human coders coded from this document, and every
automated coder received the same text. Nothing was reworded for the models.

## Why this file matters more than it looks

Everything in the study keys on this document. It is the system prompt the
language models were given, and the code parses it at run time to build the
category list, so the manual and the code cannot drift apart. Change a category
name here and both sides follow.

It also sets up the study's central contrast. Four categories are defined mainly
by what a participant says. `Drink`, `Pour`, `Clear` and `Eat` are signalled by
vocabulary, and a coder who recognises the words will usually get them right.
The other four are defined by the structure of the response rather than its
wording. Three conditions do that work: whether the response refers to acting on
an object on the table or only to the actor's own movement, whether it states two
or more intentions without a clear order, and whether it is ill-defined or out of
scope. Those four cannot be recovered from vocabulary alone, which is what makes
them the discriminating test.

## How the automated coders were given it

Not all of them received it the same way, and the difference is deliberate.

- The eight language models were given the file verbatim as a system prompt,
  followed by the response to code and an instruction to reason step by step.
- The TypeSafe coder splits the same text into the fields its API expects. The
  preamble becomes the question, and each category's definition and its include
  and exclude examples become that option's criteria. The text is used verbatim,
  and the code asserts that every criterion it sends is a substring of this file.
- The decomposed TypeSafe condition turns each category into a yes/no question,
  using the include examples as the description of a yes and the exclude examples
  as the description of a no. The paper does not report this condition.

No coder was given a summarised, paraphrased or improved version of the manual.
Where the API required a different shape, the text was rearranged but not
rewritten.

## One rule that does more work than the rest

Under `Multiple`, an Important Note governs responses that name more than one
intention. A response combining an object-action or actor-movement with drinking,
pouring, eating or clearing is coded as the latter. Where actions are stated in a
definite order, the first one wins, so "drink then eat" is `Drink` and "eat then
drink" is `Eat`.

That rule is why the decomposed condition underperforms the single question. Seven
independent yes/no answers cannot represent order. We bounded how much of the gap
that explains and it came to about 1%, so decomposition is the larger cause, but
the limitation is real and it is inherent to the approach.
