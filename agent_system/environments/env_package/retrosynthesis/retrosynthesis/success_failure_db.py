"""
Optimized Redis database for success/failure molecule-model pairs
Uses Redis db 2 with caching and batch operations for better performance
"""

import redis
import json
import logging
import time
from typing import Dict, List, Optional, Set, Tuple
from functools import lru_cache

logger = logging.getLogger(__name__)


class SuccessFailureDB:
    """Optimized Redis database for tracking successful/failed molecule-model pairs"""
    
    def __init__(self, host='localhost', port=6379, db=2, cache_ttl=300):
        """Initialize connection to Redis db 2 with smart caching"""
        self.redis_client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        self.success_key = 'success_molecule_model_pairs'
        self.failed_key = 'failed_molecule_model_pairs'
        
        # Caching attributes for full datasets
        self.cache_ttl = cache_ttl
        self._success_cache = None
        self._failed_cache = None
        self._success_cache_time = 0
        self._failed_cache_time = 0
        
        # Individual pair result cache for batch operations
        self._pair_cache = {}  # (molecule, model) -> (is_success, is_failed, timestamp)
        
        # Test connection
        try:
            self.redis_client.ping()
            logger.info(f"Connected to Redis server db {db}")
        except redis.ConnectionError:
            logger.error(f"Failed to connect to Redis server at {host}:{port} db {db}")
            raise
    
    def _is_cache_valid(self, cache_time: float) -> bool:
        """Check if cache is still valid"""
        return time.time() - cache_time < self.cache_ttl
    
    def get_successful_pairs(self, use_cache: bool = True) -> Dict[str, List[str]]:
        """Get all successful molecule-model pairs with caching"""
        if use_cache and self._success_cache is not None and self._is_cache_valid(self._success_cache_time):
            return self._success_cache
        
        data_json = self.redis_client.get(self.success_key)
        if data_json:
            self._success_cache = json.loads(data_json)
            self._success_cache_time = time.time()
            return self._success_cache
        
        self._success_cache = {}
        self._success_cache_time = time.time()
        return {}
    
    def get_failed_pairs(self, use_cache: bool = True) -> Dict[str, List[str]]:
        """Get all failed molecule-model pairs with caching"""
        if use_cache and self._failed_cache is not None and self._is_cache_valid(self._failed_cache_time):
            return self._failed_cache
            
        data_json = self.redis_client.get(self.failed_key)
        if data_json:
            self._failed_cache = json.loads(data_json)
            self._failed_cache_time = time.time()
            return self._failed_cache
            
        self._failed_cache = {}
        self._failed_cache_time = time.time()
        return {}
    
    def set_successful_pairs(self, success_data: Dict[str, List[str]]):
        """Set successful molecule-model pairs and invalidate all caches"""
        self.redis_client.set(self.success_key, json.dumps(success_data))
        # Invalidate all caches
        self._success_cache = None
        self._success_cache_time = 0
        self._pair_cache.clear()  # Clear individual pair cache too
        logger.info(f"Saved {len(success_data)} successful molecule entries")
    
    def set_failed_pairs(self, failed_data: Dict[str, List[str]]):
        """Set failed molecule-model pairs and invalidate all caches"""
        self.redis_client.set(self.failed_key, json.dumps(failed_data))
        # Invalidate all caches
        self._failed_cache = None
        self._failed_cache_time = 0
        self._pair_cache.clear()  # Clear individual pair cache too
        logger.info(f"Saved {len(failed_data)} failed molecule entries")
    
    def is_successful_pair(self, molecule_smiles: str, model_type: str) -> bool:
        """Check if a specific molecule-model pair was successful with smart caching"""
        cache_key = (molecule_smiles, model_type)
        current_time = time.time()
        
        # Check pair cache first
        if cache_key in self._pair_cache:
            is_success, _, timestamp = self._pair_cache[cache_key]
            if current_time - timestamp < self.cache_ttl:
                return is_success
            else:
                # Cache expired, remove it
                del self._pair_cache[cache_key]
        
        # Query Redis and cache result
        success_data = self.get_successful_pairs()
        is_success = molecule_smiles in success_data and model_type in success_data[molecule_smiles]
        
        # Also check failed data to cache both results
        failed_data = self.get_failed_pairs()
        is_failed = molecule_smiles in failed_data and model_type in failed_data[molecule_smiles]
        
        # Cache the result
        self._pair_cache[cache_key] = (is_success, is_failed, current_time)
        
        return is_success
    
    def is_failed_pair(self, molecule_smiles: str, model_type: str) -> bool:
        """Check if a specific molecule-model pair failed with smart caching"""
        cache_key = (molecule_smiles, model_type)
        current_time = time.time()
        
        # Check pair cache first
        if cache_key in self._pair_cache:
            _, is_failed, timestamp = self._pair_cache[cache_key]
            if current_time - timestamp < self.cache_ttl:
                return is_failed
            else:
                # Cache expired, remove it
                del self._pair_cache[cache_key]
        
        # Query Redis and cache result
        failed_data = self.get_failed_pairs()
        is_failed = molecule_smiles in failed_data and model_type in failed_data[molecule_smiles]
        
        # Also check success data to cache both results
        success_data = self.get_successful_pairs()
        is_success = molecule_smiles in success_data and model_type in success_data[molecule_smiles]
        
        # Cache the result
        self._pair_cache[cache_key] = (is_success, is_failed, current_time)
        
        return is_failed
    
    def get_successful_models(self, molecule_smiles: str) -> List[str]:
        """Get list of successful models for a specific molecule"""
        success_data = self.get_successful_pairs()
        return success_data.get(molecule_smiles, [])
    
    def get_failed_models(self, molecule_smiles: str) -> List[str]:
        """Get list of failed models for a specific molecule"""
        failed_data = self.get_failed_pairs()
        return failed_data.get(molecule_smiles, [])
    
    def get_all_molecules(self) -> Set[str]:
        """Get all molecules (both successful and failed)"""
        success_data = self.get_successful_pairs()
        failed_data = self.get_failed_pairs()
        return set(success_data.keys()) | set(failed_data.keys())
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        success_data = self.get_successful_pairs()
        failed_data = self.get_failed_pairs()
        
        total_success_pairs = sum(len(models) for models in success_data.values())
        total_failed_pairs = sum(len(models) for models in failed_data.values())
        
        all_molecules = self.get_all_molecules()
        
        return {
            'total_successful_pairs': total_success_pairs,
            'total_failed_pairs': total_failed_pairs,
            'unique_molecules': len(all_molecules),
            'successful_molecules': len(success_data),
            'failed_molecules': len(failed_data)
        }
    
    def batch_check_pairs(self, molecule_model_pairs: List[Tuple[str, str]]) -> Tuple[List[bool], List[bool]]:
        """
        Efficiently batch check multiple molecule-model pairs for success/failure status.
        Uses smart caching to only query Redis for unseen pairs.
        
        Args:
            molecule_model_pairs: List of (molecule_smiles, model_name-num_predictions) tuples
            
        Returns:
            Tuple of (success_flags, failure_flags) lists
        """
        if not molecule_model_pairs:
            return [], []
        
        current_time = time.time()
        success_flags = []
        failure_flags = []
        unseen_pairs = []
        unseen_indices = []
        
        # First pass: check cache for already seen pairs
        for i, (molecule_smiles, model_name_num_predictions) in enumerate(molecule_model_pairs):
            cache_key = (molecule_smiles, model_name_num_predictions)
            
            if cache_key in self._pair_cache:
                is_success, is_failed, timestamp = self._pair_cache[cache_key]
                # Check if cached result is still valid
                if current_time - timestamp < self.cache_ttl:
                    success_flags.append(is_success)
                    failure_flags.append(is_failed)
                    continue
                else:
                    # Cache expired, remove it
                    del self._pair_cache[cache_key]
            
            # Mark as unseen and add placeholders
            unseen_pairs.append((molecule_smiles, model_name_num_predictions))
            unseen_indices.append(i)
            success_flags.append(False)  # Placeholder
            failure_flags.append(False)  # Placeholder
        
        # Second pass: query Redis only for unseen pairs
        if unseen_pairs:
            success_data = self.get_successful_pairs()
            failed_data = self.get_failed_pairs()
            
            for idx, (molecule_smiles, model_name_num_predictions) in enumerate(unseen_pairs):
                model_name = model_name_num_predictions.split("-")[0]
                num_predictions = model_name_num_predictions.split("-")[1]
                # try:
                #     cur_num_predictions = int(num_predictions)
                # except Exception as e:
                #     cur_num_predictions = 0
                is_success = molecule_smiles in success_data and any(comb.startswith(model_name) for comb in success_data[molecule_smiles])
                is_failed = molecule_smiles in failed_data and any(comb.startswith(model_name) for comb in failed_data[molecule_smiles])
                
                # Cache the result
                cache_key = (molecule_smiles, model_name_num_predictions)
                self._pair_cache[cache_key] = (is_success, is_failed, current_time)
                
                # Update the result arrays
                result_idx = unseen_indices[idx]
                success_flags[result_idx] = is_success
                failure_flags[result_idx] = is_failed
        
        return success_flags, failure_flags
    
    def batch_get_models(self, molecule_smiles_list: List[str]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """
        Batch get successful and failed models for multiple molecules.
        
        Args:
            molecule_smiles_list: List of molecule SMILES strings
            
        Returns:
            Tuple of (successful_models_dict, failed_models_dict)
        """
        if not molecule_smiles_list:
            return {}, {}
            
        success_data = self.get_successful_pairs()
        failed_data = self.get_failed_pairs()
        
        successful_models = {}
        failed_models = {}
        
        for molecule_smiles in molecule_smiles_list:
            successful_models[molecule_smiles] = success_data.get(molecule_smiles, [])
            failed_models[molecule_smiles] = failed_data.get(molecule_smiles, [])
            
        return successful_models, failed_models
    
    def invalidate_cache(self):
        """Manually invalidate all caches"""
        self._success_cache = None
        self._failed_cache = None
        self._success_cache_time = 0
        self._failed_cache_time = 0
        self._pair_cache.clear()
        logger.info("All caches invalidated")
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics for performance monitoring"""
        current_time = time.time()
        valid_pair_cache_count = sum(
            1 for _, _, timestamp in self._pair_cache.values() 
            if current_time - timestamp < self.cache_ttl
        )
        
        return {
            'success_cache_valid': self._success_cache is not None and self._is_cache_valid(self._success_cache_time),
            'failed_cache_valid': self._failed_cache is not None and self._is_cache_valid(self._failed_cache_time),
            'success_cache_age': time.time() - self._success_cache_time if self._success_cache_time > 0 else -1,
            'failed_cache_age': time.time() - self._failed_cache_time if self._failed_cache_time > 0 else -1,
            'pair_cache_size': len(self._pair_cache),
            'valid_pair_cache_count': valid_pair_cache_count,
            'cache_ttl': self.cache_ttl
        }
    
    def clear_all(self):
        """Clear all data and invalidate cache"""
        self.redis_client.delete(self.success_key, self.failed_key)
        self.invalidate_cache()
        logger.info("Cleared all success/failure data")
