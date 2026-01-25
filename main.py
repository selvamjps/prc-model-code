import torch
import os
from core.parsers.ast_parser import ASTStructuralParser
from core.graph import GraphManager
from pipeline.dataset import QueryGenerator
from ml.embeddings import EmbeddingEngine
from ml.architecture import RipplePredictor
from pipeline.trainer import RippleTrainer
from ml.sampling import NegativeSampler
from ml.inference import RippleInference
from pipeline.evaluator import RippleEvaluator
from api.server import create_app
import uvicorn

def main():
    repo_root = "./CineVisionMicroserviceProject"
    if not os.path.exists(repo_root):
        print(f"Repo {repo_root} not found. Cloning...")
        os.system(f"git clone https://github.com/VonHumbolt/CineVisionMicroserviceProject.git {repo_root}")

    # 1. Parse Topology
    print("Step 1: Parsing Topology...")
    parser = ASTStructuralParser(repo_root)
    topo = parser.parse()

    # 2. Graph & Metadata
    print("Step 2: Building Knowledge Graph & Adjacency...")
    gm = GraphManager()
    kg = gm.build_kg(topo)
    adj_out, adj_in = gm.build_adjacency_lists(kg)
    node_ids = list(kg.nodes.keys())
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    node_metadata = gm.build_metadata(kg, topo)

    # 3. Generate Data
    print("Step 3: Generating Training Queries...")
    query_gen = QueryGenerator(topo, node_metadata, adj_out, adj_in, node_index)
    train_queries = query_gen.generate()
    print(f"Generated {len(train_queries)} queries.")

    # 4. Embeddings
    print("Step 4: Computing Embeddings...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_engine = EmbeddingEngine(device=device)
    semantic_z = emb_engine.get_semantic_embeddings(node_ids, kg, topo)
    
    # Mock structural for now
    struct_z = torch.randn((len(node_ids), 64)) 
    node_embeddings = torch.cat([semantic_z, struct_z], dim=1)

    # Pre-embed queries
    for q in train_queries:
        encoded = emb_engine.tokenizer(q["query"], return_tensors='pt', padding=True, truncation=True).to(device)
        with torch.no_grad():
            q["query_embedding"] = emb_engine.semantic_model(**encoded).last_hidden_state[:, 0, :].cpu().squeeze(0)

    # 5. Training
    print("Step 5: Training Model...")
    q_dim = semantic_z.shape[1]
    v_dim = node_embeddings.shape[1]
    model = RipplePredictor(q_dim, v_dim)
    sampler = NegativeSampler(adj_out, node_metadata, node_ids, node_index)
    trainer = RippleTrainer(model, sampler, device=device)
    trainer.train(train_queries, node_embeddings, epochs=10)

    # 6. Evaluation
    print("Step 6: Evaluating Model...")
    inference = RippleInference(model, node_embeddings, node_index, node_metadata, device=device)
    evaluator = RippleEvaluator()
    # Split queries for eval
    split = int(0.8 * len(train_queries))
    eval_queries = train_queries[split:]
    metrics = evaluator.evaluate_model(inference, eval_queries)
    print("Metrics:", metrics)

    # 7. Start API?
    print("To start the API server, run: uvicorn api.server:app")

if __name__ == "__main__":
    main()
