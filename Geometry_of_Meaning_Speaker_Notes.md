# Speaker Notes: Geometry of Meaning

## Opening introduction

“Today we are going to follow one idea from basic geometry all the way to a small retrieval-augmented generation system.

The central idea is simple:

**Similar meaning can be represented by nearby vectors.**

We will begin by manually describing concepts such as dogs, lions, cars, and bicycles with numbers. We will then learn how to compare those vectors, visualize them, search through them, and eventually use them in a RAG chatbot.

The early examples are deliberately small and artificial. That lets us see the mathematics clearly. Later, the notebook connects those same ideas to Word2Vec, Transformers, sentence embeddings, vector databases, and RAG.

As I run the cells, focus less on the Python syntax and more on the role each calculation plays in the overall system.”


# Part 1: Representing Meaning with Vectors

## Introduction

“Computers cannot directly work with the meaning of words. They need a numerical representation.

In this first part, we manually describe each concept using ten features such as `animal`, `pet`, `predator`, `vehicle`, `cargo`, and `fast`.

Every object becomes a row of numbers. That row is its vector.”

## What the code does

“The code first defines a list of features. It then creates a dictionary in which each object has one value for every feature.

A value of one means that a feature strongly applies. Zero means that it does not apply. Decimal values allow graded features. For example, speed is not treated as simply true or false.

The dictionary is converted into a NumPy matrix called `X`. The rows represent concepts, and the columns represent features.

The exercise then adds Bicycle as another vector. Later cells calculate all pairwise cosine similarities and add another feature called `apex\_predator`.”

## How to explain the image

“The heat map is a visual version of the feature matrix.

Dark blue cells represent high values. Light cells represent low values.

Notice that Dog, Cat, and Hamster have similar patterns. Lion and Tiger also have similar patterns. Vehicles light up a different set of columns.

The image already contains geometric structure, even though we have not projected it into a scatter plot yet.”

## Important outputs

“The most similar pair is Lion and Tiger, with cosine similarity close to one.

The most different pair is Hamster and Truck. Their vectors share almost no active features.

This confirms that our numerical representation roughly agrees with human intuition.”

## Teaching cue

Ask:

“If we changed the feature list, would the meaning of the vectors change?”

The answer is yes. At this stage, the representation reflects our handcrafted assumptions.


# Part 2: Angles and Cosine Similarity

## Introduction

“We now need a way to compare vectors.

For semantic vectors, magnitude is often less important than direction. Cosine similarity measures the angle between two vectors and ignores their overall length.”

## What the code does

“The code creates simple two-dimensional vectors and draws them as arrows.

It calculates cosine similarity using the dot product divided by the product of the vector lengths.

The exercises verify the calculation manually. They also multiply one vector by ten and by negative one.”

## How to explain the image

“The left side shows vectors as arrows from the origin. Arrows pointing in similar directions have high cosine similarity.

The right side reports the numerical similarities.

The important connection is:

- same direction means cosine near 1; 

- perpendicular means cosine near 0; 

- opposite direction means cosine near −1.” 

## Important outputs

“Multiplying a vector by ten does not change its cosine similarity. Its length changes, but its direction does not.

Multiplying it by negative one reverses the direction and changes the sign of the similarity.

This demonstrates why cosine similarity is useful for meaning: it compares patterns rather than scale.”

## Teaching cue

Emphasize:

“Cosine similarity does not ask how far the endpoints are apart. It asks whether the vectors point in the same direction.”


# Part 3: Geometry Beyond Two Dimensions

## Introduction

“Our examples have used two dimensions because we can draw them. Real embeddings can contain hundreds or thousands of dimensions.

The formula does not change when the number of dimensions increases.”

## What the code does

“The code defines three vectors in two dimensions and corresponding vectors in three dimensions.

It displays the first group in a normal coordinate system and the second in a three-dimensional coordinate system.

An exercise then creates random five-dimensional vector pairs and calculates their cosine similarities.”

## How to explain the image

“The two panels illustrate that vectors can be compared in either two or three dimensions.

In three dimensions, the visual representation becomes more difficult, but the concepts of length, direction, angle, and cosine remain the same.

Beyond three dimensions, we lose the ability to draw the complete space. We do not lose the ability to calculate within it.”

## How to interpret the random results

“The random five-dimensional similarities vary. Some are positive, some negative, and some closer to zero.

A similarity such as 0.95 would therefore be unusually high and would provide strong evidence that the vectors are related.”

## Teaching cue

“Visualization is optional. The mathematics is not.”


# Part 4: The Strange Geometry of High Dimensions

## Introduction

“High-dimensional spaces behave differently from the two-dimensional spaces we encounter in everyday geometry.

One of the most important effects is that random vectors become almost perpendicular.”

## What the code does

“The code generates 2,000 random vector pairs at several dimensionalities: 2, 5, 10, 50, 100, and 300 dimensions.

It normalizes the vectors, calculates their cosine values, converts those values into angles, and records the mean and standard deviation.”

## How to explain the image

“The plot shows that the average angle remains near 90 degrees.

More importantly, the spread becomes narrower as dimensionality increases. In two dimensions, random angles vary widely. In 300 dimensions, they concentrate tightly around 90 degrees.

Random vectors therefore tend to be nearly orthogonal in high-dimensional space.”

## Why this matters

“If most unrelated vectors have similarity close to zero, a pair with high similarity stands out clearly.

This is useful for embeddings. Meaningful similarity becomes detectable against a background of almost orthogonal, unrelated vectors.”

## Teaching cue

“The important change is not the average. The average is already near 90 degrees. The important change is the shrinking variation around that average.”


# Part 5: Meaning Becomes Geometry

## Introduction

“We now return to the semantic feature matrix from Part 1.

Those vectors have ten dimensions, so we cannot plot them directly. We use Singular Value Decomposition to create a two-dimensional view.”

## What the code does

“The code first centers the matrix by subtracting the mean of every feature.

It then computes:

**X = UΣVᵀ**

The code keeps the first two singular dimensions and constructs coordinates with the first two columns of `U`, scaled by the corresponding singular values.

Each object is then plotted and labeled.

The Wolf exercise adds a new feature vector, recomputes the decomposition, and draws a new projection.”

## How to explain the first image

“The scatter plot contains three natural regions:

- pets; 

- predators; 

- vehicles. 

Dog, Cat, and Hamster are close because their feature vectors are similar. Lion and Tiger are almost on top of each other. Car, Bus, Truck, Train, and Bicycle occupy the vehicle region.

The algorithm has not been given explicit cluster labels. The groups emerge from the feature patterns.”

## How to explain Bicycle

“Bicycle is near the vehicles because it has the `vehicle` and `transport` features.

It is not identical to the motor vehicles because its values for features such as speed, cargo, and domestic use differ.”

## How to explain the Wolf image

“Wolf appears close to Lion and Tiger because it shares the predator, mammal, wild, and animal features.

Its small domestic value pulls it slightly toward the pet region.

The exact orientation of the plot is not important. The meaningful information is the relative position of the points.”

## Interpretation warning

“This is a compressed map. It preserves major structure, but it does not preserve every relationship perfectly.

Also, when Wolf is added, the projection is recomputed. The coordinate system changes slightly, so all points may move.”

## Teaching cue

“Do not interpret component 1 and component 2 as individual features. Each component is a weighted combination of the original features.”


# Part 6: PCA, Visualizing High-Dimensional Spaces

## Introduction

“Part 5 showed the projection procedure. Part 6 explains why those particular directions are useful.

Principal Component Analysis finds directions that capture the largest amount of variance.”

## What the code does

“The notebook uses the singular values from the SVD calculation.

It squares them and divides by their total to obtain the proportion of variance explained by each component.

It then calculates cumulative explained variance.”

## How to explain the image

“The left panel is a scree plot.

The blue bars show how much variance each individual principal component explains. The red line shows the cumulative amount.

The right panel shows the semantic projection using the first two components.”

## Important outputs

“The first component explains about 62.6 percent of the variance.

The first two together explain about 90.9 percent.

The first three explain about 96.7 percent.

That tells us why the two-dimensional picture works reasonably well: it preserves most, although not all, of the variation in this toy dataset.”

## Distinction from Part 5

“SVD is the matrix factorization used to calculate the directions.

PCA is the interpretation of those directions as axes of maximum variance when the data has been centered.”

## Teaching cue

“PCA reveals structure that is already present. It does not invent the clusters.”

Use the notebook’s analogy:

“A spotlight does not place furniture in a room. It only makes the existing furniture visible.”


# Part 7: Vector Search and Nearest Neighbors

## Introduction

“Once concepts and documents are vectors, search becomes a geometry problem.

A query is embedded as another vector, and we rank documents by cosine similarity.”

## What the code does

“The code creates a small two-dimensional embedding space for animals and vehicles.

It defines a query vector and computes its cosine similarity with every document vector.

The results are sorted from highest to lowest, and the top results are highlighted.”

## How to explain the image

“The query is displayed as a distinct point or marker.

Lines or visual emphasis connect it to the most similar documents.

For a pet-like query, the closest results are Dog, Cat, and Hamster.

When the query is changed to `\[-0.7, -0.5\]`, it points toward the vehicle region.”

## Important output

“The vehicle-oriented query returns Bus, Truck, and Car as its top three results.

This is the core of semantic vector search:

1. embed the query; 

2. compare it with stored vectors; 

3. sort by similarity; 

4. return the top-k.” 

## Teaching cue

“Top-1 returns one answer. Top-k preserves several possible pieces of evidence, which is usually more useful for RAG.”


# Part 8: RAG, First Look

## Introduction

“Vector search retrieves information. It does not write an answer.

Retrieval-Augmented Generation connects search to a language model.”

## What the code does

“This part draws the conceptual RAG pipeline rather than calling a real language model.

The stages are:

1. user question; 

2. embed the query; 

3. vector search; 

4. select top-k context; 

5. let the language model generate an answer.” 

## How to explain the image

“Read the diagram from left to right.

The question begins as text. The embedding model converts it into a vector. Vector search finds related documents. Their text becomes context for the language model. The model generates an answer using that context.”

## Failure points

“If the embeddings are poor, retrieval fails and the wrong context reaches the model.

If the language model is weak, it may misunderstand good context or express the answer badly.

RAG separates these two types of failure, which makes the system easier to diagnose.”

## Teaching cue

“RAG does not make the model automatically correct. It gives the model evidence from which to answer.”


# Part 9: Learning Embeddings from Context

## Introduction

“Our first vectors were designed manually. Real embedding systems learn their representations from text.

The guiding idea is the distributional hypothesis: words used in similar contexts tend to have related meanings.”

## What the code does

“The code draws several sentences containing the word `dog`, such as a dog barking, running, or being a loyal pet.

The shared word is connected to its surrounding contexts.”

## How to explain the image

“The image shows that meaning can be inferred from repeated usage.

A model sees that `dog` frequently occurs near words such as `barks`, `runs`, `park`, `loyal`, and `pet`.

Another word that appears in similar surroundings will tend to receive a similar embedding.”

## Important interpretation

“Similar context does not necessarily mean synonymy.

For example, `doctor` and `patient` may appear in similar sentences while representing different roles.

Embeddings capture patterns of use and association, not dictionary definitions alone.”

## Teaching cue

“Part 1 tells the model which features matter. Here, the model discovers useful patterns from data.”


# Part 10: SVD and Latent Semantic Embeddings

## Introduction

“We now apply SVD to language data rather than to our handcrafted semantic feature matrix.

This is the basic idea behind Latent Semantic Analysis.”

## What the code does

“The code builds a term-document co-occurrence matrix.

Rows represent terms such as dog, cat, bark, meow, pet, truck, and cargo. Columns represent documents. A value records how often a term appears in a document.

SVD compresses this sparse matrix into two-dimensional term embeddings.”

## How to explain the image

“One panel shows the original co-occurrence matrix. It is sparse, meaning that many entries are zero.

The other panel shows the terms in a dense latent space.

Dog, cat, bark, meow, and pet appear together because they occur in related documents. Truck and cargo form another region.”

## Important interpretation

“Terms do not need to occur in exactly the same document to become related. They can be connected through shared patterns across several documents.

SVD captures this latent structure and replaces long, sparse count vectors with shorter, dense vectors.”

## Limitation

“This is a linear method. It cannot fully represent word order, complex syntax, or context-dependent meaning.”

## Teaching cue

“Part 5 used SVD to visualize an existing feature space. Part 10 uses SVD to learn latent semantic dimensions from co-occurrence data.”


# Part 11: Word2Vec and Neural Embeddings

## Introduction

“SVD learns from an explicit co-occurrence matrix. Word2Vec learns from a prediction task.

Instead of constructing the full matrix first, a neural model processes local windows of text.”

## What the code does

“The diagram illustrates the skip-gram objective.

The center word is `dog`. The model attempts to predict surrounding words such as `barks`, `runs`, `pet`, and `loyal`.

During training, the internal representation of `dog` becomes useful for predicting its contexts. That representation is retained as the word embedding.”

## How to explain the image

“The center box is the input word. The surrounding boxes are context words.

The arrows represent the prediction task: given the center word, predict which words are likely to appear around it.”

## SVD versus Word2Vec

“SVD factors an explicitly created matrix.

Word2Vec learns through repeated neural prediction steps, usually with stochastic gradient descent.

Both methods produce dense vectors, but they reach them through different training procedures.”

## Analogical structure

“The well-known vector arithmetic example suggests that some semantic relationships behave like directions in the space.

This means the space contains more than clusters. It can contain approximately consistent semantic offsets.”

## Teaching cue

“The embedding is not a manually assigned label. It is a useful internal representation learned while solving a prediction task.”


# Part 12: Attention and Contextual Embeddings

## Introduction

“Word2Vec gives one vector to each word type.

That creates a problem for words with multiple meanings. `Bank` in `river bank` should not have exactly the same representation as `bank account`.

Transformers generate contextual embeddings.”

## What the code does

“The code defines a sentence: `The dog chased the cat`.

It assigns example attention weights from the token `chased` to every token in the sentence and displays those weights as horizontal bars.”

## How to explain the image

“The longer bars indicate stronger attention.

`Chased` gives large weights to `dog` and `cat` because they identify the participants in the action.

The weights are not a complete explanation of the model, but they demonstrate how one token can gather information from other tokens.”

## Contextual interpretation

“In another sentence, such as `The police chased the suspect`, the same word should attend to different nouns.

The resulting representation of `chased` therefore depends on the sentence.”

## Key distinction

“A token embedding is the initial vocabulary lookup.

A contextual embedding is produced after the Transformer has combined information from the entire sequence.”

## Teaching cue

“The word is the same, but the vector changes because the context changes.”


# Part 13: The Transformer Encoder Architecture

## Introduction

“Attention is one component of a Transformer encoder. This section shows how the components fit together.”

## What the code does

“The code draws a vertical architecture diagram containing:

- token embeddings and positional encoding; 

- multi-head self-attention; 

- residual connection and normalization; 

- feed-forward network; 

- another residual connection and normalization; 

- contextual token representations.” 

## How to explain the image

“Read the diagram from bottom to top.

The model starts with token representations and adds positional information because attention alone does not know word order.

Multi-head attention lets tokens exchange information in several representation subspaces.

The feed-forward network transforms each token representation.

Residual paths preserve earlier information and help train deep networks. Normalization stabilizes the values.”

## Important interpretation

“One encoder layer refines every token using information from the sequence. Stacking layers allows increasingly complex contextual relationships to emerge.”

## Teaching cue

“Attention handles communication between tokens. The feed-forward network handles transformation within each token position.”


# Part 14: Sentence Embeddings

## Introduction

“A Transformer encoder produces one contextual vector per token.

Vector search normally needs one fixed-size vector for an entire sentence or document.”

## What the code does

“The code draws the tokens from `the dog chased the cat`.

Arrows combine their token vectors into one sentence vector through a pooling operation.”

## How to explain the image

“The top row represents the separate token vectors.

The lower representation is the pooled sentence embedding.

Regardless of whether the sentence contains five words or fifty, the result must have the same number of dimensions so that cosine similarity can compare it with other sentence vectors.”

## Common pooling methods

“Mean pooling averages token vectors.

Another common method uses a special classification token or a learned pooling layer.

Mean pooling is simple, but it can dilute highly important tokens by averaging them with unimportant ones.”

## Retrieval implication

“The query and documents normally need compatible embedding representations. Otherwise, their directions do not have a shared semantic interpretation.”

## Teaching cue

“Pooling converts a variable-length sequence into a fixed-length search key.”


# Part 15: Contrastive Learning

## Introduction

“How do we train sentence embeddings so that cosine similarity becomes meaningful?

A common answer is contrastive learning.”

## What the code does

“The code creates an anchor point, a positive example, and several negative examples.

The first panel shows their initial positions. The second illustrates the desired training effect: the positive moves toward the anchor while negatives move away.”

## How to explain the image

“The anchor might be a query.

The positive might be a relevant document or a paraphrase.

The negatives are unrelated texts.

Training adjusts the model so that the anchor and positive receive similar vectors, while the anchor and negatives receive different vectors.”

## Example

“For `dog`:

- `puppy` should move closer; 

- `truck` should move farther away. 

After successful training, semantically related examples form neighborhoods.”

## Teaching cue

“The model is not simply memorizing labels. It is shaping the geometry of the embedding space.”


# Part 16: Hard Negative Mining

## Introduction

“Not all negative examples teach the model equally well.

An obviously unrelated example may produce very little useful learning.”

## What the code does

“The code plots a query for `pet animal`, relevant results such as Dog and Cat, a hard negative such as Lion, and an easy negative such as Truck.”

## How to explain the image

“Truck is far away and clearly wrong. The model can reject it easily.

Lion is much closer because it shares the concepts `animal`, `mammal`, and possibly `predator`. However, it is not the intended result for a pet query.

Lion is therefore a hard negative.”

## Why hard negatives matter

“Hard negatives force the model to learn fine distinctions instead of only broad categories.

The model must learn that being an animal is not sufficient. The domestic or pet relationship matters too.”

## Risk

“A supposed hard negative may actually be relevant. Treating a relevant result as negative pushes useful examples apart and damages the embedding space.”

## Teaching cue

“Easy negatives teach category boundaries. Hard negatives refine those boundaries.”


# Part 17: Approximate Nearest Neighbor Search

## Introduction

“Our toy search compares the query with every stored vector.

That is exact search. It becomes expensive when a database contains millions of vectors.”

## What the code does

“The code generates 80 points and a query.

The exact-search panel draws comparisons from the query to all points.

The approximate-search panel highlights only a promising region around the query.”

## How to explain the image

“On the left, every vector is considered. This maximizes retrieval accuracy but requires more computation.

On the right, the system searches only a subset of likely candidates.

Approximate nearest-neighbor methods organize the space so that the search can quickly reach a relevant neighborhood.”

## Trade-off

“We trade a small amount of recall for substantial improvements in speed and scalability.

The result may occasionally miss a true nearest neighbor, but the search can be much faster.”

## ANN families

“Examples include:

- graph methods such as HNSW; 

- tree-based partitioning; 

- clustering and quantization methods. 

Their common goal is to avoid scanning every vector.”

## Teaching cue

“Approximate does not mean random. It means strategically limiting where we search.”


# Part 18: Building a Mini Vector Database

## Introduction

“We now combine storage and similarity search into a minimal vector database.”

## What the code does

“The notebook defines a `MiniVectorDB` class.

The database stores:

- document IDs; 

- vectors; 

- document text. 

The `add` method inserts a new item.

The `search` method calculates cosine similarity between a query and every stored vector, sorts the results, and returns the top-k.”

## How to explain the image

“The plot shows the stored documents, the query, and the retrieved results.

Animal documents are located near the pet query. Vehicle documents occupy another region.

The highlighted points are the top results returned by the database.”

## Exercises and outputs

“A train document is added near the vehicle region. It does not enter the top three for a pet query, which demonstrates that unrelated additions do not necessarily disturb the relevant ranking.

The threshold-search function returns only results whose similarity reaches a minimum score.”

## Production interpretation

“A real vector database would usually store additional metadata such as:

- source; 

- timestamp; 

- language; 

- tags; 

- access permissions; 

- document links. 

That metadata can be used for filtering, authorization, citation, or hybrid search.”

## Teaching cue

“This class is deliberately simple, but its interface already contains the essential ideas: add vectors and search vectors.”


# Part 19: RAG in Detail

## Introduction

“The vector database retrieves text. The next step is to place that text into a prompt for the language model.”

## What the code does

“The code asks which animals are commonly kept as pets.

It searches the mini vector database and returns relevant document passages.

It then creates a prompt containing:

- the question; 

- the retrieved context; 

- instructions for answering.” 

## Explaining the output

“The printed prompt lets us inspect exactly what would be sent to a language model.

Relevant passages about dogs, cats, and hamsters are included as evidence.

The citation exercise modifies the instruction so that the answer should identify the document IDs supporting its claims.”

## Why this is important

“Retrieval and generation remain separate operations.

The vector database identifies evidence. The language model interprets and communicates that evidence.

If the final answer is wrong, we can ask two different diagnostic questions:

1. Did retrieval supply the correct context? 

2. Did generation use that context correctly?” 

## Image note

“This section is primarily textual. Instead of a chart, the important artifact is the assembled prompt itself.

Read the prompt aloud so that students can see that RAG is, at its core, a carefully constructed transfer of retrieved evidence into the model’s context.”

## Teaching cue

“The quality of the answer is limited by both the retrieved evidence and the instructions given to the generator.”


# Part 20: Building a Complete RAG Chatbot

## Introduction

“This final part joins all the earlier components into one end-to-end pipeline.

The generation step is simulated so that the notebook works without an external API key.”

## What the code does

“The code performs four main operations:

1. represent the user question with a query vector; 

2. retrieve the top documents from the mini vector database; 

3. combine their text into a context block; 

4. create a prompt and produce a simulated answer. 

A second example runs the question `What transports cargo?`

The final exercise defines a small interactive loop using `input()`, although it remains commented out so that running the entire notebook will not pause for user input.”

## How to explain the pipeline image

“The diagram summarizes the complete system:

**User Question → Embed → Vector Search → Build Prompt → LLM Answer**

Each box corresponds to a concept developed earlier in the notebook.

Embedding comes from the geometry sections. Vector search comes from Parts 7, 17, and 18. Prompt construction comes from Part 19. Generation completes the interaction.”

## How to interpret the cargo example

“The query correctly retrieves the truck document first.

It also retrieves Bicycle very highly because the simplified two-dimensional vectors place it in a similar transport direction.

This is a valuable example of an imperfect retrieval result. The vector space is deliberately small and cannot represent every distinction between transport and cargo.”

## Failure modes to discuss

“Three broad failure categories are:

- **Retrieval failure:** relevant evidence is missing or ranked too low. 

- **Prompt failure:** the instructions do not clearly tell the model how to use the evidence. 

- **Generation failure:** the model ignores, misinterprets, or adds unsupported information. 

Possible mitigations include better embeddings, improved chunking, metadata filters, reranking, score thresholds, clearer prompts, and citation requirements.”

## Teaching cue

“The chatbot is not one model performing magic. It is a pipeline. Each stage has a defined responsibility and a possible failure mode.”


# Closing summary

“Let us finish by tracing the complete progression.

We began by turning concepts into manually designed vectors.

We learned that cosine similarity compares vector directions.

We saw that high-dimensional geometry makes meaningful similarity stand out.

SVD and PCA allowed us to reveal and visualize structure.

We then replaced handcrafted features with representations learned from context through co-occurrence, Word2Vec, attention, and Transformers.

Pooling converted token representations into sentence embeddings.

Contrastive learning shaped the space, and hard negatives sharpened its boundaries.

Nearest-neighbor search allowed us to retrieve related documents. Approximate search made that idea scalable. A vector database organized the vectors, text, and metadata.

Finally, RAG connected retrieval to generation.

The entire notebook therefore rests on one central correspondence:

**similar meaning ↔ nearby vectors**

Once that correspondence works well, semantic search and RAG become applications of geometry.”

## Final question for the class

“If the final chatbot gives a poor answer, where would you investigate first: the embedding, the retrieval results, the constructed prompt, or the generator?

There is no single correct choice. The important lesson is that we can inspect each stage separately.”

