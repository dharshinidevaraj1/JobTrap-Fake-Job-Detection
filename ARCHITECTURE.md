# System Architecture

```mermaid
flowchart TD
 A[User enters job ad] --> B[Streamlit UI]
 B --> C[Text cleaning and tokenization]
 C --> D[Vocabulary encoding and padding]
 D --> E[Trained BiLSTM]
 E --> F[Sigmoid fraud probability]
 F --> G[Class decision]
 G --> H[Result shown to user]
```
