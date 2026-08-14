from __future__ import division
from __future__ import print_function

import time
import os

from sklearn.model_selection import KFold

from objective import *
from metrics import *
from models import *
from utils import *

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# tensorflow config
config = tf.ConfigProto()
config.gpu_options.allow_growth = True

# Settings
flags = tf.app.flags
FLAGS = flags.FLAGS
flags.DEFINE_string('log_file', "log/SLMGAE_BC.txt", 'log file name.')
flags.DEFINE_float('learning_rate', 0.001, 'Initial learning rate.')
flags.DEFINE_integer('epochs', 200, 'Number of epochs to train.')
flags.DEFINE_integer('eva_epochs', 100, 'Number of epochs to evaluate')
flags.DEFINE_integer('hidden1', 128, 'Number of units in hidden layer 1.')
flags.DEFINE_integer('hidden2', 64, 'Number of units in hidden layer 2.')
flags.DEFINE_integer('nn_size', 45, 'Number of K for the KNN')
flags.DEFINE_float('dropout', 0.3, 'Dropout rate (1 - keep probability).')
flags.DEFINE_float('Alpha', 0.5, 'Coefficient of support view loss.')
flags.DEFINE_float('Coe', 1.0, 'Coefficient of support view loss.')
flags.DEFINE_float('Beta', 2.0, 'Coefficient of final loss.')
flags.DEFINE_integer('early_stopping', 20, 'Tolerance for early stopping (# of epochs).')

size_matrix = 332
pos_edge, neg_edge, adjs_orig = load_BC_data()

np.random.shuffle(pos_edge)
np.random.shuffle(neg_edge)

# Store original adjacency matrix (without diagonal entries) for later
adj_orig = sp.csr_matrix((np.ones(len(pos_edge)), (pos_edge[:, 0], pos_edge[:, 1])), shape=(size_matrix, size_matrix))
adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
adj_orig.eliminate_zeros()

roc_arr, aupr_arr, f1_arr = [], [], []

for run in range(50):
    seed = np.random.randint(0, 1000000)
    np.random.seed(seed)
    tf.set_random_seed(seed)
    print(f"\n===== Run {run+1}/50 | Seed: {seed} =====")

    # K-Fold Test
    k_round = 0
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    pos_edge_kf = kf.split(pos_edge)
    neg_edge_kf = kf.split(neg_edge)

    roc_pair, aupr_pair, f1_pair, train_time = [], [], [], []
    training_loss, testing_loss = [], []
    best_weights = None

    for train_pos, test_pos in pos_edge_kf:
        _, test_neg = next(neg_edge_kf)

        tf.reset_default_graph()
        k_round += 1
        print("Training in the %02d fold..." % k_round)

        row = pos_edge[train_pos, 0]
        col = pos_edge[train_pos, 1]
        val = np.ones(len(train_pos))
        adj = sp.csr_matrix((val, (row, col)), shape=(size_matrix, size_matrix))
        adj = adj + adj.T
        adjs = adjs_orig[0: 5]
        adjs.append(adj)

        num_nodes = adj.shape[0]
        num_edges = adj.sum()

        # build test set
        test_edges = pos_edge[test_pos]
        neg_test_edges = neg_edge[test_neg[:len(test_pos)]]
        test_set = np.vstack((test_edges, neg_test_edges))

        train_edges = pos_edge[train_pos]

        x, y = np.triu_indices(num_nodes, k=1)
        test_x, test_y = test_set[:, 0], test_set[:, 1]
        train_index = set(zip(x, y)) - set(zip(test_x, test_y))
        train_neg_index = train_index - set(zip(row, col))

        train_index = np.array(list(train_index))
        train_neg_index = np.array(list(train_neg_index))

        # build features
        features = sparse_to_tuple(adj)
        num_features = features[2][1]
        features_nonzero = features[1].shape[0]

        supports = []
        for a in adjs:
            supports.append(preprocess_graph(a))
        num_supports = len(supports)

        placeholders = {
                'support': [tf.sparse_placeholder(tf.float32, name='adj_{}'.format(_)) for _ in range(num_supports)],
                'features': tf.sparse_placeholder(tf.float32, name='features'),
                'adj_orig': tf.sparse_placeholder(tf.float32, name='adj_orig'),
                'dropout': tf.placeholder_with_default(0., shape=(), name='dropout'),
            }

        # Create model
        model = SLMGAE_BC(placeholders, num_features, features_nonzero, num_nodes, num_supports - 1,
                    name=f'SLMGAE_{k_round}')

        # Create optimizer
        with tf.name_scope('optimizer'):
            opt = Optimizer(
                supp=model.support_recs,
                main=model.main_rec,
                preds=model.reconstructions,
                labels=tf.sparse_tensor_to_dense(placeholders['adj_orig'], validate_indices=False),
                num_nodes=num_nodes,
                num_edges=num_edges,
                index=train_index
            )

        # Initialize session
        sess = tf.Session(config=config)
        sess.run(tf.global_variables_initializer())

        adj_label = sparse_to_tuple(adj_orig)

        # Construct feed dictionary
        feed_dict = construct_feed_dict(supports, features, adj_label, placeholders)

        # Train model
        eva_score, cost_val, epoch = [], [], 0
        best_total = [float('inf'),float('inf'),float('inf'),float('inf')]
        patience, best_epoch = 0, 0

        tt = time.time()
        for epoch in range(FLAGS.epochs):
            t = time.time()

            feed_dict = construct_feed_dict(supports, features, adj_label, placeholders)
            feed_dict.update({placeholders['dropout']: FLAGS.dropout})

            tensores_a_ejecutar = [
                opt.opt_op,
                opt.cost,
                opt.loss_main,
                opt.loss_preds,
                opt.loss_supp
            ]
            # One update of parameter matrices
            #_, avg_cost = sess.run([opt.opt_op, opt.cost], feed_dict=feed_dict)

            resultado = sess.run(tensores_a_ejecutar, feed_dict=feed_dict)
            
            avg_cost = resultado[1]
            loss_main_val = resultado[2]
            loss_preds_val = resultado[3]
            loss_supp_val = resultado[4]

            if avg_cost < best_total[0]:
                best_total[0] = avg_cost
                best_total[1] = loss_main_val
                best_total[2] = loss_preds_val
                best_total[3] = loss_supp_val
                patience = 0
                best_epoch = epoch
                best_weights = sess.run(tf.trainable_variables())
            else:
                patience += 1
                if patience == FLAGS.early_stopping:
                    break

        train_time.append(time.time() - tt)
        print('Optimization Finished!')
        #Restaurar modelo
        vars = tf.trainable_variables()
        assign_ops = [v.assign(val) for v, val in zip(vars, best_weights)]
        sess.run(assign_ops)

        feed_dict.update({placeholders['dropout']: 0})
        adj_rec = sess.run(model.predict(), feed_dict=feed_dict)

        # roc, aupr, f1 = evalution_cmf(adj_rec, test_set)
        roc, aupr, f1 = evalution(adj_rec, train_edges, test_edges)


        roc_pair.append(roc)
        aupr_pair.append(aupr)
        f1_pair.append(f1)

    roc_arr.append(np.mean(roc_pair))
    aupr_arr.append(np.mean(aupr_pair))
    f1_arr.append(np.mean(f1_pair))

log(f'ROC: {roc_arr}')
log(f'AUPR: {aupr_arr}')
log(f'F1: {f1_arr}')
