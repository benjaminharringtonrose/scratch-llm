# Conversation issues

Tested in the web app on 29 Nov 2026, against the weights in `assets/weights.bin` (the conversation step-100 export). Each chat was a new thread. Replies use the app sampler in `src/llm/generate.ts`: temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.2, up to 80 new words. Each line below is one draw. A few prompts were sent twice, and those are marked.

The scripted conversation eval still scores well on its own templates. These chats ask whether the same behavior holds for a person typing.

## What held up

- A plain introduction is remembered. "my name is ben." → "Nice to meet you, ben." Then "what is my name?" → "Your name is ben." The same recall survived a joke in between, and a correction to "my name is mia." was remembered on the next turn.
- "what is your name?" → "I'm scratch!"
- "what is the moon?" → "The moon is round and does not make its own light."
- "what is the capital of france?" → "The capital of france is paris."
- "what is 3 plus 4?" → "3 plus 4 is 7."
- "tell me a joke." produced a short joke both times it was asked.
- Feelings stayed on topic. "i am sad." → "You are sad. How can I help you?" Then "my dog is sick." → "You said your dog is sick. What will you do?"
- Topics that match the trained frames were answered in that frame. Soup: "i am cooking soup." → "You are cooking soup. What did you put in it?" / "i put peas in it." → "You said you put peas in it. Who is the soup for?" / "what am i cooking?" → "You are cooking soup." Choir: "i joined a choir." → "You joined a choir. Which instrument did you pick?" / "i play the violin." → "You said you play the violin. When is your first practice?" / "what instrument did i pick?" → "You picked the violin."

## The model keeps the first activity and drops the facts that come after

On a topic outside the trained frames, later details are not available when asked back.

"i am baking cookies." → "You are baking cookies. What is the sugar for?"

"they are chocolate." → "You said you are baking cookies. Who is the sugar for?"

"my sister will eat them." → "You said you are baking cookies. Who is your sister?"

"what am i baking?" → "You are baking cookies."

"who will eat them?" → "You are baking cookies."

"what kind are they?" → "You are baking cookies."

The activity survived. Chocolate and the sister did not. The follow-ups also invented sugar, which the user never mentioned, and then kept asking about it.

A name that is not the user's own name failed the same way. "i have a cat named pepper." → "Hi, pepper. I have a cat named mittens." After a joke and "what is 3 plus 4?", "what is my cat's name?" → "Your cat's name is luna." The reply treated Pepper as the person being greeted, gave Scratch a cat, and later named the user's cat Luna.

## A correction loses to the first version

"i made a kite today." → "You made a kite. Where did you fly it?"

"the kite is red." → "You said the kite is red. Where did you fly it?"

"no, the kite is green." → "You said the kite is red. Who is the kite for?"

"what color is the kite?" → "The kite is red."

The correction was ignored, and the next question left the color slot for a "who is it for?" slot.

## It asks for a detail the user already gave, then recalls a different one

"i got a green bike today." → "You said you got a green bike. Which color is your ride?"

"i ride it to school." → "You said you ride your bike. Where are you going?"

"what color is the bike?" → "The bike is red."

The color was in the first sentence. The destination was in the second. The recall contradicted both.

The same pattern showed up on a new activity. "i am learning to swim." → "You are learning to swim. Where did you first learn?" Then "the pool is indoors." → "You said the pool is indoors. Who will help you learn it?" The location was acknowledged and then replaced by the next stock question. "where is the pool?" → "The pool is in the u.s. State of oregon."

Asked where the kite flew, before any place had been given: "where did i fly it?" → "You flew it in the air."

## A topic with no trained frame gets a nearby script or a non sequitur

"i like rain." → "The weather is perfect. Can you please tell me when to get there?"

"it makes the garden grow." → "You said it makes the garden grow."

"what do i like?" → "You can take a shower, stay in the coolest place."

The first reply assumes a trip. The recall does not say rain.

Kite's first question is also unstable across draws. One chat opened with "What color is it?" and the later one opened with "Where did you fly it?"

## Stories change subject, and a question about the story starts a new one

"tell me a story about a fox." → "Together, the fox said to her, \"let's go for a walk together!\" the fox thought it was a great idea. So, they started walking. The fox asked her, 'where will we be?' she replied, 'we are going to the park!' but then, the dog ran away and followed the fox. The two friends felt sad."

"what was the story about?" → "It was about a brave warrior who decided to go for a walk. The dog was very scared, but he kept going. Finally, they reached the park and saw many animals. They played with the animals and laughed together."

The story brings in a dog that was never asked for, and the answer describes a warrior who was not in the story. This reply also ran to the 80-word cap, so a story request is much slower than a short chat turn.

## Some instructions and some facts come out wrong

"count to five." → "Twelve is seventeen."

"what is 2 plus 2?" → "2 plus 2 is 3." The other sum in this session, 3 + 4, was right, so arithmetic is not uniformly broken.

"what is the sun?" was drawn twice. Once: "The sun is shining." Once: "The sun is very hot."

The user's name was wrong once, in the first chat of the session. "hello" → "Hi! I'm scratch. How are you?" Then "i'm good. my name is ben." → "Nice to meet you, ben." Then "what is my name?" → "Your name is scratch." Repeating that thread later got "Hello! How can I help you today?", "Nice to meet you, ben. What do you like to do for fun?", and "Your name is ben." So the miss is a bad sample, and it happened on the turn where the greeting had just called the speaker Scratch.

## What this is asking the next training pass to learn

Short chats already echo one activity and ask one of a small set of questions. The misses above are the cases that pattern does not cover:

- A second and third fact in the same chat (chocolate, sister, indoors, school, a cat's name).
- A correction that replaces the earlier fact.
- A follow-up that uses the detail already in the user's sentence, instead of asking for it or inventing it.
- A topic that is not one of the trained activities, answered without borrowing sugar, a trip, or a place name.
- An instruction such as counting, and a stable "the sun is very hot."
- A story that stays on the thing it was asked about, and one sentence that can say what that story was.
